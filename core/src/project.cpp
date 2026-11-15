/* Projects (docs/design/project.md, steps 1-3): the memory each graph holds per device, by kind (weights, state, working memory), budgets per
 * device, and a lease around each run that is checked against them. The default project has no budgets: it only counts, and code that does not
 * use a project behaves as before. Eviction (step 5) is not here yet: a lease that does not fit is refused, with every graph that holds memory
 * on that device listed. */
#include "graph.h"
#include <cinttypes>
#include <cmath>
#include <cstring>
#include <unistd.h>
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif

using namespace sk;

namespace {

/* what a graph holds on one target (backend:device), by kind */
struct Row {
	std::string device, phys;
	uint64_t total = 0;                        /* the device's memory */
	uint64_t weights = 0, working = 0, shared = 0, state = 0, plan_memory = 0;
	std::map<uint64_t, uint64_t> ids;          /* weight buffers (sk_plan_memory.weight_ids): shared buffers are counted once */
	std::map<const void *, uint64_t> st;       /* state tensors (one KV cache bound to two graphs is counted once) */
	bool from_plan = true, resident = true, placed = false;
	uint64_t ew = 0, es = 0, ea = 0;           /* a placed graph: the placement's own estimate (weights, state, activations and workspace) */
	uint64_t wbytes() const { if (ids.empty()) return weights; uint64_t s = 0; for (auto &e : ids) s += e.second; return s; }
};
typedef std::map<std::string, Row> Rows;       /* per target */

struct Holder {
	std::string name;
	int rank = SK_RANK_NORMAL;
	int running = 0;
	uint64_t runs = 0;
	std::weak_ptr<Compiled> c;
	const Compiled *ckey = nullptr;            /* the plan its rows were made from */
	std::vector<StateRef> st;
	Rows rows;
	bool fresh = false;
};

uint64_t host_ram()
{
#ifdef __APPLE__
	uint64_t ram = 0; size_t len = sizeof ram;
	if (sysctlbyname("hw.memsize", &ram, &len, nullptr, 0) == 0) return ram;
	return 0;
#else
	long pages = sysconf(_SC_PHYS_PAGES), psz = sysconf(_SC_PAGE_SIZE);
	return pages > 0 && psz > 0 ? (uint64_t)pages * (uint64_t)psz : 0;
#endif
}

/* a device of a backend by its name (or "cuda:0" for "ggml-cuda:0"): its physical id and memory; false: none */
bool find_device(BackendRec *be, const std::string &name, std::string *dev, std::string *phys, uint64_t *total)
{
	const sk_backend_device *ds = nullptr;
	size_t n = 0;
	if (name == "cpu" || name == "host") { *dev = "cpu"; *phys = "host"; *total = host_ram(); return true; }
	if (!be->b.devices || be->b.devices(be->b.state, &ds, &n) != SK_OK) return false;
	for (int pass = 0; pass < 2; pass++)
		for (size_t k = 0; k < n; k++) {
			std::string dn = ds[k].name;
			bool hit = pass == 0 ? dn == name : dn.size() > name.size() && dn.compare(dn.size() - name.size(), name.size(), name) == 0 && dn[dn.size() - name.size() - 1] == '-';
			if (!hit) continue;
			*dev = dn;
			*phys = ds[k].physical_id && *ds[k].physical_id ? ds[k].physical_id : dn;
			*total = ds[k].memory_bytes;
			if (ds[k].host_accessible && *phys == "host" && !*total) *total = host_ram();
			return true;
		}
	return false;
}

bool has_kinds(const BackendRec *be) { return be->b.struct_size >= offsetof(sk_backend, plan_memory_kinds) + sizeof be->b.plan_memory_kinds && be->b.plan_memory_kinds; }
bool has_reside(const BackendRec *be) { return be->b.struct_size >= offsetof(sk_backend, plan_reside) + sizeof be->b.plan_reside && be->b.plan_reside; }
bool has_shared(const BackendRec *be) { return be->b.struct_size >= offsetof(sk_backend, plan_memory_shared) + sizeof be->b.plan_memory_shared && be->b.plan_memory_shared; }

/* one compiled plan's memory into rows (ps: it is a stage of a placement, on that target) */
void plan_rows(BackendRec *be, void *plan, const PlacedStage *ps, Rows &rows)
{
	sk_plan_memory m;
	memset(&m, 0, sizeof m);
	m.struct_size = sizeof m;
	m.resident = true;
	uint64_t need = 0, sh = 0;
	if (has_kinds(be) && be->b.plan_memory_kinds(be->b.state, plan, &m) == SK_OK) need = m.weights + m.working;
	else {
		memset(&m, 0, sizeof m);
		m.resident = true;
		if (be->b.plan_memory && be->b.plan_memory(be->b.state, plan, &need) != SK_OK) need = 0;
		m.working = need;   /* (a backend that does not say: all of it counted as working memory) */
	}
	if (has_shared(be) && (be->b.plan_memory_shared(be->b.state, plan, &sh) != SK_OK || sh > m.working)) sh = 0;
	std::string dev, phys, target;
	uint64_t total = 0;
	if (ps) { target = ps->target; dev = ps->device; phys = ps->phys; total = ps->total; }
	else {
		if (!find_device(be, m.device ? m.device : "cpu", &dev, &phys, &total)) { dev = m.device ? m.device : "cpu"; phys = "host"; total = host_ram(); }
		target = be->name + ":" + dev;
	}
	Row &r = rows[target];
	r.device = dev; r.phys = phys; r.total = total;
	r.weights += m.weights;
	r.working += m.working - sh;
	if (sh > r.shared) r.shared = sh;
	r.plan_memory += need;
	for (size_t i = 0; i < m.nweights; i++) r.ids[m.weight_ids[i]] = m.weight_bytes[i];
	if (!m.resident) r.resident = false;
}

bool is_on(const Row &r, const DLDevice &d)
{
	if (device_is_host(d)) return r.phys == "host";
	std::string n = device_name_of(d);
	return r.device == n || (r.device.size() > n.size() && r.device.compare(r.device.size() - n.size(), n.size(), n) == 0 && r.device[r.device.size() - n.size() - 1] == '-');
}

/* the memory of a graph's plan per target: its weights and working memory from the backend, its state from the tensors bound to its run (a
 * placed graph: its stages; those not compiled yet by the placement's estimate) */
Rows rows_of(const std::shared_ptr<Compiled> &c, const std::vector<StateRef> &st)
{
	Rows rows;
	if (!c || !c->plan) return rows;
	if (c->be == &placer_rec) {
		std::vector<PlacedStage> ps;
		placed_stages(c->plan, ps);
		for (const PlacedStage &s : ps) {
			if (s.plan && s.be) plan_rows(s.be, s.plan, &s, rows);
			Row &r = rows[s.target];
			r.device = s.device; r.phys = s.phys; r.total = s.total;
			r.placed = true;
			r.ew += s.w; r.es += s.s; r.ea += s.a + s.ws;
			r.state += s.s;
			if (!s.plan) { r.from_plan = false; r.weights += s.w; r.working += s.a + s.ws; }
		}
	} else {
		plan_rows(c->be, c->plan, nullptr, rows);
		for (auto &e : rows)
			for (const StateRef &x : st)
				if (is_on(e.second, x.device) && !e.second.st.count(x.data)) { e.second.st[x.data] = x.bytes; e.second.state += x.bytes; }
	}
	for (auto &e : rows) e.second.working += e.second.shared;   /* (the memory the plans of a device share, once) */
	return rows;
}

const char *rank_name(int r) { return r == SK_RANK_BACKGROUND ? "background" : r == SK_RANK_INTERACTIVE ? "interactive" : "normal"; }

std::string gb(uint64_t b)
{
	char s[32];
	if (b >= (1ull << 30)) snprintf(s, sizeof s, "%.2f GB", b / 1073741824.0);
	else if (b >= (1ull << 20)) snprintf(s, sizeof s, "%.0f MB", b / 1048576.0);
	else snprintf(s, sizeof s, "%.0f KB", b / 1024.0);
	return s;
}

std::string esc(const std::string &v)
{
	std::string o;
	for (char ch : v) {
		if (ch == '"' || ch == '\\') { o += '\\'; o += ch; }
		else if ((unsigned char)ch < 0x20) o += ' ';
		else o += ch;
	}
	return o;
}

std::string graph_name(const sk_graph *g)
{
	if (!g->proj_name.empty()) return g->proj_name;
	for (const std::string &kv : g->metadata) if (kv.compare(0, 6, "model=") == 0 && kv.size() > 6) return kv.substr(6);
	return "graph";
}

void bound_plans(Bound *b, std::set<std::shared_ptr<Compiled>> &out)
{
	if (b->compiled) out.insert(b->compiled);
	for (auto &e : b->expanded) if (e.second) bound_plans(e.second.get(), out);
}

} // namespace

struct sk_project {
	std::atomic<uint32_t> rc{1};
	std::mutex mu;
	struct Dev { std::string target, phys; uint64_t total = 0, budget = 0, reserve = 0; double fraction = 0; int role = SK_ROLE_COMPUTE; };
	std::vector<Dev> devs;
	std::atomic<bool> budgets{false};
	std::map<const sk_graph *, Holder> holders;
	uint64_t leases = 0, refused = 0;
	bool is_default = false;

	/* the most the project's graphs may hold on a physical device together (UINT64_MAX: no budget there) */
	uint64_t cap(const std::string &phys) const
	{
		uint64_t c = UINT64_MAX;
		for (const Dev &d : devs) {
			if (d.phys != phys) continue;
			if (d.budget && d.budget < c) c = d.budget;
			if (d.fraction > 0 && d.total) c = std::min<uint64_t>(c, (uint64_t)(d.fraction * (double)d.total));
			if (d.reserve && d.total) c = std::min<uint64_t>(c, d.total > d.reserve ? d.total - d.reserve : 0);
		}
		return c;
	}
};

namespace {

sk_project *default_project()
{
	static sk_project *p = [] { sk_project *x = new sk_project; x->is_default = true; return x; }();
	return p;
}

/* the holders' rows made again (after their weights moved). Plugins are asked without the project's lock held: a backend's completion thread
 * gives leases back under its own locks */
void refresh(sk_project *p)
{
	std::vector<std::pair<const sk_graph *, std::pair<std::shared_ptr<Compiled>, std::vector<StateRef>>>> todo;
	{
		std::lock_guard<std::mutex> l(p->mu);
		for (auto &h : p->holders) todo.push_back({ h.first, { h.second.c.lock(), h.second.st } });
	}
	std::vector<Rows> made;
	for (auto &t : todo) made.push_back(rows_of(t.second.first, t.second.second));
	std::lock_guard<std::mutex> l(p->mu);
	for (size_t i = 0; i < todo.size(); i++) {
		auto it = p->holders.find(todo[i].first);
		if (it == p->holders.end() || it->second.c.lock() != todo[i].second.first) continue;
		it->second.rows = std::move(made[i]);
		it->second.ckey = todo[i].second.first.get();
		it->second.fresh = true;
	}
}

/* what the holders other than `self` hold on a physical device together: weights (resident buffers, each once), state (each tensor once), working
 * memory (the largest: a device's plans share it), and per holder name what it holds there (for messages); p->mu held */
struct Held { uint64_t weights = 0, state = 0, working = 0; std::map<uint64_t, uint64_t> ids; std::map<const void *, uint64_t> st;
	struct Who { std::string name; int rank; int running; uint64_t weights = 0, state = 0, working = 0; bool resident = true; };
	std::vector<Who> who; };

Held held_on(sk_project *p, const std::string &phys, const sk_graph *self)
{
	Held h;
	std::map<std::pair<std::string, int>, size_t> at;
	for (auto &e : p->holders) {
		if (e.first == self) continue;
		for (auto &rr : e.second.rows) {
			const Row &r = rr.second;
			if (r.phys != phys) continue;
			auto k = std::make_pair(e.second.name, e.second.rank);
			if (!at.count(k)) { at[k] = h.who.size(); h.who.push_back({ e.second.name, e.second.rank, 0 }); }
			Held::Who &w = h.who[at[k]];
			w.running += e.second.running;
			if (r.resident) {
				if (r.ids.empty()) { h.weights += r.weights; w.weights += r.weights; }
				for (auto &i : r.ids) if (!h.ids.count(i.first)) { h.ids[i.first] = i.second; h.weights += i.second; w.weights += i.second; }
			} else w.resident = false;
			for (auto &s : r.st) if (!h.st.count(s.first)) { h.st[s.first] = s.second; h.state += s.second; w.state += s.second; }
			if (r.placed) { h.state += r.state; w.state += r.state; }
			h.working = std::max(h.working, r.working);
			w.working = std::max(w.working, r.working);
		}
	}
	return h;
}

std::string held_words(const Held &h)
{
	std::string s;
	for (size_t i = 0; i < h.who.size(); i++) {
		const Held::Who &w = h.who[i];
		s += (i ? "; '" : "'") + w.name + "' (" + rank_name(w.rank) + (w.running ? ", running" : ", idle") + ": ";
		s += w.resident ? "weights " + gb(w.weights) : std::string("weights not on the device");
		if (w.state) s += ", state " + gb(w.state);
		s += ", working memory " + gb(w.working) + ")";
	}
	return s;
}

std::string held_json(const Held &h)
{
	std::string s = "[";
	char b[256];
	for (size_t i = 0; i < h.who.size(); i++) {
		const Held::Who &w = h.who[i];
		snprintf(b, sizeof b, "%s{\"name\":\"", i ? "," : "");
		s += b + esc(w.name);
		snprintf(b, sizeof b, "\",\"rank\":\"%s\",\"running\":%s,\"resident\":%s,\"weights\":%" PRIu64 ",\"state\":%" PRIu64 ",\"working\":%" PRIu64 "}",
			rank_name(w.rank), w.running ? "true" : "false", w.resident ? "true" : "false", w.weights, w.state, w.working);
		s += b;
	}
	return s + "]";
}

std::string row_json(const Row &r)
{
	char b[512];
	snprintf(b, sizeof b, "{\"device\":\"%s\",\"physical\":\"%s\",\"weights\":%" PRIu64 ",\"state\":%" PRIu64 ",\"working\":%" PRIu64 ",\"total\":%" PRIu64
		",\"source\":\"%s\",\"plan_memory\":%" PRIu64 ",\"resident\":%s", esc(r.device).c_str(), esc(r.phys).c_str(), r.weights, r.state, r.working,
		r.weights + r.state + r.working, r.from_plan ? "plan" : "estimate", r.plan_memory, r.resident ? "true" : "false");
	std::string s = b;
	if (r.placed) {
		snprintf(b, sizeof b, ",\"estimate\":{\"weights\":%" PRIu64 ",\"state\":%" PRIu64 ",\"activations\":%" PRIu64 "}", r.ew, r.es, r.ea);
		s += b;
	}
	return s + "}";
}

sk_project *project_of(const sk_graph *g) { return g->project ? g->project : default_project(); }

} // namespace

namespace sk {

sk_status lease_begin(sk_graph *g, RunPrep &rp, sk_project **lease)
{
	*lease = nullptr;
	std::vector<StateRef> st;
	for (const DLManagedTensorVersioned *t : rp.ins) {
		if (!t) continue;
		const DLTensor &d = t->dl_tensor;
		uint64_t n = 1;
		for (int i = 0; i < d.ndim; i++) n *= (uint64_t)d.shape[i];
		st.push_back({ (const char *)d.data + d.byte_offset, (n * d.dtype.bits * std::max<uint16_t>(d.dtype.lanes, 1) + 7) / 8, d.device });
	}
	{
		std::lock_guard<std::mutex> l(g->last_mu);
		g->last_c = rp.c;
		g->last_state = st;
	}
	sk_project *p = project_of(g);
	bool check = p->budgets.load();
	Rows mine;
	if (check) mine = rows_of(rp.c, st);   /* (without the project's lock: see refresh()) */
	std::unique_lock<std::mutex> l(p->mu);
	auto it = p->holders.find(g);
	bool fresh_holder = it == p->holders.end();
	if (fresh_holder) {
		Holder h;
		h.name = graph_name(g);
		h.rank = g->proj_rank;
		it = p->holders.emplace(g, std::move(h)).first;
		if (p->is_default) g->in_default = true;
	}
	Holder &h = it->second;
	if (check) {
		/* per physical device of the plan: what it needs there next to what the others hold, against the budget */
		std::map<std::string, Row> need;   /* per physical device: this graph's rows together */
		for (auto &e : mine) {
			Row &n = need[e.second.phys];
			if (n.device.empty()) n.device = e.second.device;
			n.phys = e.second.phys;
			n.weights += e.second.ids.empty() ? e.second.weights : 0;
			for (auto &i : e.second.ids) n.ids[i.first] = i.second;
			for (auto &s : e.second.st) n.st[s.first] = s.second;
			if (e.second.placed) n.state += e.second.state;
			n.working = std::max(n.working, e.second.working);
		}
		for (auto &e : need) {
			uint64_t cap = p->cap(e.first);
			if (cap == UINT64_MAX) continue;
			Held o = held_on(p, e.first, g);
			uint64_t w = e.second.weights, w_new = e.second.weights, s = e.second.state, s_new = e.second.state;
			for (auto &i : e.second.ids) { w += i.second; if (!o.ids.count(i.first)) w_new += i.second; }
			for (auto &x : e.second.st) { s += x.second; if (!o.st.count(x.first)) s_new += x.second; }
			uint64_t held = o.weights + o.state + o.working;
			uint64_t total = o.weights + w_new + o.state + s_new + std::max(o.working, e.second.working);
			if (total <= cap) continue;
			std::string name = h.name;
			std::string msg = "'" + name + "' does not fit on " + e.second.device + " in this project: it needs " + gb(w + s + e.second.working)
				+ " there (weights " + gb(w) + ", working memory " + gb(e.second.working) + (s ? ", state " + gb(s) : std::string()) + "), and the project allows "
				+ gb(cap) + " there, ";
			if (o.who.empty()) msg += "so it does not fit even alone. Give the project more of " + e.second.device + " (Project::setBudget()), or run it on a device with more memory.";
			else msg += "of which " + gb(held) + " is held by " + held_words(o) + ". To make room: give the project more of " + e.second.device
				+ " (Project::setBudget()), let go of a model you no longer use (unset it so its graphs are released), move a model's weights off the device (Graph::reside('host')), or run '"
				+ name + "' on another device.";
			char b[512];
			snprintf(b, sizeof b, "{\"device\":\"%s\",\"physical\":\"%s\",\"graph\":\"%s\",\"budget\":%" PRIu64 ",\"needs\":{\"weights\":%" PRIu64 ",\"state\":%" PRIu64 ",\"working\":%" PRIu64 ",\"total\":%" PRIu64 "},\"held\":",
				esc(e.second.device).c_str(), esc(e.first).c_str(), esc(name).c_str(), cap, w, s, e.second.working, w + s + e.second.working);
			std::string detail = b + held_json(o) + "}";
			bool shared = false;   /* its weights also another holder's: they stay */
			for (auto &i : e.second.ids) if (o.ids.count(i.first)) shared = true;
			for (auto &x : p->holders) if (x.first != g) for (auto &rr : x.second.rows) for (auto &i : e.second.ids) if (rr.second.ids.count(i.first)) shared = true;
			p->refused++;
			if (fresh_holder) p->holders.erase(it);   /* (a refused run holds nothing: what it brought is given back below) */
			l.unlock();
			/* the weights compile put on the device for this run are given back (the next run brings them back) */
			if (!shared && rp.c->be != &placer_rec && has_reside(rp.c->be)) { rp.c->be->b.plan_reside(rp.c->be->b.state, rp.c->plan, SK_RESIDE_DROP); refresh(p); }
			return fail_detail(SK_E_DOES_NOT_FIT, msg.c_str(), detail.c_str());
		}
	}
	h.c = rp.c;
	h.st = st;
	if (check) { h.rows = std::move(mine); h.ckey = rp.c.get(); h.fresh = true; }
	else if (h.ckey != rp.c.get()) { h.fresh = false; h.ckey = rp.c.get(); }
	h.running++;
	h.runs++;
	p->leases++;
	sk_project_retain(p);
	*lease = p;
	return SK_OK;
}

void lease_end(sk_project *p, const sk_graph *g)
{
	if (!p) return;
	{
		std::lock_guard<std::mutex> l(p->mu);
		auto it = p->holders.find(g);
		if (it != p->holders.end() && it->second.running > 0) it->second.running--;
	}
	sk_project_release(p);
}

void project_forget(sk_graph *g)
{
	if (g->project) { std::lock_guard<std::mutex> l(g->project->mu); g->project->holders.erase(g); }
	if (g->in_default) { sk_project *d = default_project(); std::lock_guard<std::mutex> l(d->mu); d->holders.erase(g); }
}

sk_status project_compile_failed(sk_graph *g, sk_status st)
{
	sk_project *p = project_of(g);
	if (st != SK_E_OUT_OF_MEMORY || !(g->project || p->budgets.load())) return st;
	std::string why = last_error()->message;
	refresh(p);
	std::lock_guard<std::mutex> l(p->mu);
	std::set<std::string> phys;
	for (auto &e : p->holders) for (auto &r : e.second.rows) phys.insert(r.second.phys);
	std::string msg = "'" + graph_name(g) + "' did not fit its device when it was compiled (" + why + ").", detail = "{\"graph\":\"" + esc(graph_name(g)) + "\",\"devices\":{";
	bool first = true;
	for (const std::string &ph : phys) {
		Held o = held_on(p, ph, g);
		if (o.who.empty()) continue;
		msg += " Held on " + (ph == "host" ? std::string("host memory") : ph) + ": " + held_words(o) + ".";
		detail += (first ? "\"" : ",\"") + esc(ph) + "\":" + held_json(o);
		first = false;
	}
	msg += " To make room: let go of a model you no longer use, move a model's weights off the device (Graph::reside('host')), or run this one on another device.";
	detail += "}}";
	return fail_detail(SK_E_DOES_NOT_FIT, msg.c_str(), detail.c_str());
}

} // namespace sk

SK_API sk_status sk_project_create(sk_project **out)
{
	if (!out) return fail(SK_E_INVALID_ARGUMENT, "sk_project_create(): NULL argument");
	*out = new sk_project;
	return SK_OK;
}

SK_API sk_status sk_project_default(sk_project **out)
{
	if (!out) return fail(SK_E_INVALID_ARGUMENT, "sk_project_default(): NULL argument");
	*out = default_project();
	sk_project_retain(*out);
	return SK_OK;
}

SK_API void sk_project_retain(sk_project *p) { if (p) p->rc.fetch_add(1); }

SK_API void sk_project_release(sk_project *p)
{
	if (!p || p->is_default || p->rc.fetch_sub(1) != 1) return;
	delete p;
}

SK_API sk_status sk_project_set_device(sk_project *p, const char *target, uint64_t budget, double fraction, uint64_t reserve, int role)
{
	if (!p || !target) return fail(SK_E_INVALID_ARGUMENT, "sk_project_set_device(): NULL argument");
	if (fraction < 0 || fraction > 1 || std::isnan(fraction)) return fail(SK_E_VALUE, "A budget fraction is between 0 and 1 (it is %g for '%s')", fraction, target);
	if (role != SK_ROLE_COMPUTE && role != SK_ROLE_OVERFLOW) return fail(SK_E_VALUE, "Unknown device role %d", role);
	std::string t = target, dev, phys, full;
	uint64_t total = 0;
	bool found = false;
	size_t colon = t.find(':');
	BackendRec *named = colon != std::string::npos ? backend_find(t.substr(0, colon).c_str()) : nullptr;
	if (t == "cpu" || t == "host") { found = true; full = "cpu"; phys = "host"; total = host_ram(); }   /* (host memory, whichever backend uses it) */
	if (named && !found) found = find_device(named, t.substr(colon + 1), &dev, &phys, &total), full = named->name + ":" + dev;
	for (size_t i = 0; i < backend_count() && !found; i++) {
		BackendRec *be = backend_at(i);
		if (be == &placer_rec) continue;
		if ((found = find_device(be, t, &dev, &phys, &total))) full = be->name + ":" + dev;
	}
	if (!found) return fail(SK_E_VALUE, "No device '%s' (Skein\\devices() lists them: 'ggml:ggml-cuda:0', 'cuda:0' or 'cpu')", target);
	std::lock_guard<std::mutex> l(p->mu);
	sk_project::Dev *d = nullptr;
	for (auto &x : p->devs) if (x.target == full) d = &x;
	if (!d) { p->devs.push_back({}); d = &p->devs.back(); }
	d->target = full; d->phys = phys; d->total = total;
	d->budget = budget; d->fraction = fraction; d->reserve = reserve; d->role = role;
	bool any = false;
	for (auto &x : p->devs) if (x.budget || x.fraction > 0 || x.reserve) any = true;
	p->budgets = any;
	return SK_OK;
}

SK_API sk_status sk_project_attach(sk_project *p, const sk_graph *g, const char *name, int rank, sk_graph **out)
{
	if (!p || !g || !out) return fail(SK_E_INVALID_ARGUMENT, "sk_project_attach(): NULL argument");
	if (rank < SK_RANK_BACKGROUND || rank > SK_RANK_INTERACTIVE) return fail(SK_E_VALUE, "Unknown rank %d (background, normal or interactive)", rank);
	sk_graph *n = nullptr;
	sk_status st = sk_graph_with_metadata(g, nullptr, 0, &n);   /* (a copy) */
	if (st != SK_OK) return st;
	if (n->project) sk_project_release(n->project);
	n->project = p->is_default ? nullptr : p;
	if (n->project) sk_project_retain(p);
	if (name) n->proj_name = name;
	n->proj_rank = rank;
	*out = n;
	return SK_OK;
}

SK_API sk_status sk_graph_memory(sk_graph *g, char **json_out)
{
	if (!g || !json_out) return fail(SK_E_INVALID_ARGUMENT, "sk_graph_memory(): NULL argument");
	std::shared_ptr<Compiled> c;
	std::vector<StateRef> st;
	{
		std::lock_guard<std::mutex> l(g->last_mu);
		c = g->last_c.lock();
		st = g->last_state;
	}
	Rows rows = rows_of(c, st);
	std::string s = "{";
	bool first = true;
	for (auto &e : rows) { s += (first ? "\"" : ",\"") + esc(e.first) + "\":" + row_json(e.second); first = false; }
	*json_out = strdup((s + "}").c_str());
	return SK_OK;
}

SK_API sk_status sk_graph_reside(sk_graph *g, int where)
{
	if (!g) return fail(SK_E_INVALID_ARGUMENT, "sk_graph_reside(): NULL argument");
	if (where != SK_RESIDE_DEVICE && where != SK_RESIDE_HOST && where != SK_RESIDE_DROP) return fail(SK_E_VALUE, "Unknown residency %d", where);
	std::set<std::shared_ptr<Compiled>> plans;
	{
		std::lock_guard<std::recursive_mutex> l(g->mu);
		for (auto &e : g->cache) if (e.second) bound_plans(e.second.get(), plans);
	}
	{
		std::lock_guard<std::mutex> l(g->last_mu);
		if (auto c = g->last_c.lock()) plans.insert(c);
	}
	for (const auto &c : plans) {
		if (!c->plan) continue;
		std::vector<std::pair<BackendRec *, void *>> ps;
		if (c->be == &placer_rec) {
			std::vector<PlacedStage> st;
			placed_stages(c->plan, st);
			for (auto &s : st) if (s.plan && s.be) ps.push_back({ s.be, s.plan });
		} else ps.push_back({ c->be, c->plan });
		for (auto &x : ps) {
			if (!has_reside(x.first)) continue;   /* (it keeps its weights where they are) */
			sk_status st = x.first->b.plan_reside(x.first->b.state, x.second, where);
			if (st != SK_OK) return st;
		}
	}
	refresh(project_of(g));
	if (g->project && g->in_default) refresh(default_project());
	return SK_OK;
}

SK_API sk_status sk_project_json(sk_project *p, char **json_out)
{
	if (!p || !json_out) return fail(SK_E_INVALID_ARGUMENT, "sk_project_json(): NULL argument");
	refresh(p);
	std::lock_guard<std::mutex> l(p->mu);
	char b[512];
	std::string s = "{\"default\":";
	s += p->is_default ? "true" : "false";
	s += ",\"devices\":[";
	for (size_t i = 0; i < p->devs.size(); i++) {
		const sk_project::Dev &d = p->devs[i];
		uint64_t cap = p->cap(d.phys);
		snprintf(b, sizeof b, "%s{\"target\":\"%s\",\"physical\":\"%s\",\"memory\":%" PRIu64 ",\"budget\":%" PRIu64 ",\"fraction\":%.17g,\"reserve\":%" PRIu64 ",\"allowed\":%" PRIu64 ",\"role\":\"%s\"",
			i ? "," : "", esc(d.target).c_str(), esc(d.phys).c_str(), d.total, d.budget, d.fraction, d.reserve, cap == UINT64_MAX ? d.total : cap, d.role == SK_ROLE_OVERFLOW ? "overflow" : "compute");
		s += b;
		Held o = held_on(p, d.phys, nullptr);
		snprintf(b, sizeof b, ",\"held\":{\"weights\":%" PRIu64 ",\"state\":%" PRIu64 ",\"working\":%" PRIu64 ",\"total\":%" PRIu64 "}}", o.weights, o.state, o.working, o.weights + o.state + o.working);
		s += b;
	}
	s += "],\"graphs\":[";
	bool first = true;
	for (auto &e : p->holders) {
		const Holder &h = e.second;
		snprintf(b, sizeof b, "%s{\"name\":\"", first ? "" : ",");
		s += b + esc(h.name);
		snprintf(b, sizeof b, "\",\"rank\":\"%s\",\"running\":%d,\"runs\":%" PRIu64 ",\"memory\":{", rank_name(h.rank), h.running, h.runs);
		s += b;
		bool f2 = true;
		for (auto &r : h.rows) { s += (f2 ? "\"" : ",\"") + esc(r.first) + "\":" + row_json(r.second); f2 = false; }
		s += "}}";
		first = false;
	}
	snprintf(b, sizeof b, "],\"leases\":%" PRIu64 ",\"refused\":%" PRIu64 "}", p->leases, p->refused);
	*json_out = strdup((s + b).c_str());
	return SK_OK;
}
