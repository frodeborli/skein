// SPDX-License-Identifier: MIT OR Apache-2.0
/* Projects (docs/design/project.md): the memory each graph holds per device, by kind (weights, state, working memory), budgets per device, a
 * lease around each run (its turn on each device, by rank; its memory), eviction at safe points (idle models' weights, then lower-ranked
 * models' idle state, to host memory, a file or the spill directory), waiting leases, and the arrangement of placed graphs by how often
 * they run. The default project only counts, and checks budgets once some are set: code that does not use a project behaves as before. */
#include "graph.h"
#include "place/plc.h"
#include <optional>
#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <condition_variable>
#include <deque>
#include <thread>
#include <set>
#include <ctime>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <unistd.h>
#include <sys/stat.h>

using namespace sk;

namespace {

/* what a graph holds on one target (backend:device), by kind */
struct Row {
	std::string device, phys;
	uint64_t total = 0;                        /* the device's memory */
	uint64_t weights = 0, working = 0, shared = 0, state = 0, plan_memory = 0;
	std::map<uint64_t, uint64_t> ids;          /* weight buffers (sk_plan_memory.weight_ids): shared buffers are counted once */
	std::map<uint64_t, uint64_t> drop, host;   /* per buffer: bytes read again from a file when dropped; bytes kept in host memory while away */
	std::map<const void *, uint64_t> st;       /* state tensors (one KV cache bound to two graphs is counted once) */
	std::set<const void *> params;             /* (archs round 9) the captured tensors its compiled plans read there (data pointers) */
	bool from_plan = true, resident = true, placed = false;
	uint64_t ew = 0, es = 0, ea = 0;           /* a placed graph: the placement's own estimate (weights, state, activations and workspace) */
	uint64_t temps = 0, fixed = 0;             /* (cleanup 3) what the device holds besides the plans' buffers, as the backend says (the largest of its plans'):
	                                            * temporaries, its fixed part; *_unknown: a plan of the row did not say */
	bool temps_unknown = false, fixed_unknown = false;
	uint64_t wbytes() const { if (ids.empty()) return weights; uint64_t s = 0; for (auto &e : ids) s += e.second; return s; }
};
typedef std::map<std::string, Row> Rows;       /* per target */

struct Holder {
	std::string name;
	int rank = SK_RANK_NORMAL;
	std::chrono::steady_clock::time_point used{};   /* its last lease */
	std::chrono::steady_clock::time_point started{};   /* its last run's start: the lease granted and what it needed brought back */
	std::optional<std::chrono::steady_clock::time_point> ended;   /* the end of its last lease (none yet) */
	std::optional<double> gap;                      /* seconds between the end of one of its runs and its next lease (a moving average) */
	int running = 0;
	uint64_t runs = 0;
	std::weak_ptr<Compiled> c;
	std::weak_ptr<Compiled> ckey;              /* the plan its rows were made from (compared by its control block, which no other plan can reuse while this holds it: a raw address was reused by a later plan) */
	std::vector<StateRef> st;
	std::vector<const void *> params;          /* the data of the captured tensors its last run read (its own graph's: rows_of()) */
	Rows rows;
};

static bool same_plan_as(const std::weak_ptr<Compiled> &a, const std::shared_ptr<Compiled> &b) { return !a.owner_before(b) && !b.owner_before(a); }

/* a device of a backend by its name (or "cuda:0" for "ggml-cuda:0"): its physical id and memory; false: none */
bool find_device(BackendRec *be, const std::string &name, std::string *dev, std::string *phys, uint64_t *total)
{
	const sk_backend_device *ds = nullptr;
	size_t n = 0;
	if (name == "cpu" || name == "host") { *dev = "cpu"; *phys = "host"; *total = host_memory_total(); return true; }
	if (!be->b.devices || backend_devices(be, &ds, &n) != SK_OK) return false;
	for (int pass = 0; pass < 2; pass++)
		for (size_t k = 0; k < n; k++) {
			std::string dn = ds[k].name;
			bool hit = pass == 0 ? dn == name : dn.size() > name.size() && dn.compare(dn.size() - name.size(), name.size(), name) == 0 && dn[dn.size() - name.size() - 1] == '-';
			if (!hit) continue;
			*dev = dn;
			*phys = ds[k].physical_id && *ds[k].physical_id ? ds[k].physical_id : dn;
			*total = ds[k].memory_bytes;
			if (ds[k].host_accessible && *phys == "host" && !*total) *total = host_memory_total();
			return true;
		}
	return false;
}

/* (round 99) whether a device ("backend:device" or a backend's device name) is a GPU by what its backend reports (sk_backend_device.kind) */
static bool device_is_gpu(const std::string &name)
{
	for (size_t i = 0; i < backend_count(); i++) {
		BackendRec *be = backend_at(i);
		const sk_backend_device *ds = nullptr;
		size_t n = 0;
		if (be == &placer_rec || !be->b.devices || backend_devices(be, &ds, &n) != SK_OK) { clear_error(); continue; }
		for (size_t k = 0; k < n; k++) if (ds[k].name && (name == ds[k].name || name == be->name + ":" + ds[k].name)) return ds[k].kind == SK_DEVICE_KIND_GPU;
	}
	return false;
}

/* (compiler 4) whether a device ("backend:device") did not start: SK_DEVICE_UNAVAILABLE, set once by its backend. The default device and a saved
 * project's devices are chosen again without it */
static bool target_unavailable(const std::string &target)
{
	for (size_t i = 0; i < backend_count(); i++) {
		BackendRec *be = backend_at(i);
		const sk_backend_device *ds = nullptr;
		size_t n = 0;
		if (be == &placer_rec || !be->b.devices || backend_devices(be, &ds, &n) != SK_OK) { clear_error(); continue; }
		for (size_t k = 0; k < n; k++) if (ds[k].name && target == be->name + ":" + ds[k].name) return (ds[k].flags & SK_DEVICE_UNAVAILABLE) != 0;
	}
	return false;
}

/* (round 104) the runs a device takes in flight at once (sk_backend_device.max_in_flight; at least one) */
static int in_flight_of(const std::string &name)
{
	for (size_t i = 0; i < backend_count(); i++) {
		BackendRec *be = backend_at(i);
		const sk_backend_device *ds = nullptr;
		size_t n = 0;
		if (be == &placer_rec || !be->b.devices || backend_devices(be, &ds, &n) != SK_OK) { clear_error(); continue; }
		for (size_t k = 0; k < n; k++) if (ds[k].name && (name == ds[k].name || name == be->name + ":" + ds[k].name)) return ds[k].max_in_flight > 1 ? (int)ds[k].max_in_flight : 1;
	}
	return 1;
}

/* the free memory a backend reported for a physical device when it found it (the most any of its devices says; 0: not known) */
static uint64_t free_found(const std::string &phys)
{
	uint64_t fr = 0;
	for (size_t i = 0; i < backend_count(); i++) {
		BackendRec *be = backend_at(i);
		const sk_backend_device *ds = nullptr;
		size_t n = 0;
		if (be == &placer_rec || !be->b.devices || backend_devices(be, &ds, &n) != SK_OK) { clear_error(); continue; }
		for (size_t k = 0; k < n; k++) {
			std::string id = ds[k].physical_id && *ds[k].physical_id ? ds[k].physical_id : ds[k].name ? ds[k].name : "";
			if (id == phys && ds[k].free_memory > fr) fr = ds[k].free_memory;
		}
	}
	return fr;
}

bool has_reside(const BackendRec *be) { return be->b.struct_size >= offsetof(sk_backend, plan_reside) + sizeof be->b.plan_reside && be->b.plan_reside; }
bool has_shared(const BackendRec *be) { return be->b.struct_size >= offsetof(sk_backend, plan_memory_shared) + sizeof be->b.plan_memory_shared && be->b.plan_memory_shared; }

/* one compiled plan's memory into rows (ps: it is a stage of a placement, on that target) */
void plan_rows(BackendRec *be, void *plan, const PlacedStage *ps, Rows &rows)
{
	sk_plan_memory m;
	uint64_t need = 0, sh = 0;
	if (plan_memory_of(be, plan, m)) need = m.weights + m.working;
	else {
		plan_memory_of(nullptr, nullptr, m);   /* (set up only: nothing said) */
		if (be->b.plan_memory && be->b.plan_memory(be->b.state, plan, &need) != SK_OK) need = 0;
		m.working = need;   /* (a backend that does not say: all of it counted as working memory) */
	}
	if (has_shared(be) && (be->b.plan_memory_shared(be->b.state, plan, &sh) != SK_OK || sh > m.working)) sh = 0;
	std::string dev, phys, target;
	uint64_t total = 0;
	if (ps) { target = ps->target; dev = ps->device; phys = ps->phys; total = ps->total; }
	else {
		if (!find_device(be, m.device ? m.device : "cpu", &dev, &phys, &total)) { dev = m.device ? m.device : "cpu"; phys = "host"; total = host_memory_total(); }
		target = be->name + ":" + dev;
	}
	Row &r = rows[target];
	r.device = dev; r.phys = phys; r.total = total;
	r.weights += m.weights;
	r.working += m.working - sh;
	if (sh > r.shared) r.shared = sh;
	r.plan_memory += need;
	if (m.temporaries == SK_MEMORY_UNKNOWN) r.temps_unknown = true; else r.temps = std::max(r.temps, m.temporaries);
	if (m.fixed == SK_MEMORY_UNKNOWN) r.fixed_unknown = true; else r.fixed = std::max(r.fixed, m.fixed);
	for (size_t i = 0; i < m.nweights; i++) {
		uint64_t &b = r.ids[m.weight_ids[i]];   /* (ternary round 9: a buffer two plans read parts of: the larger part) */
		b = std::max(b, m.weight_bytes[i]);
		if (m.weight_droppable) r.drop[m.weight_ids[i]] = m.weight_droppable[i];
		if (m.weight_host) r.host[m.weight_ids[i]] = m.weight_host[i];
	}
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
/* the data of a run's captured tensors, read while its graph holds them */
static std::vector<const void *> param_data(const std::vector<const DLManagedTensorVersioned *> &params)
{
	std::vector<const void *> v;
	for (const DLManagedTensorVersioned *t : params) if (t) v.push_back((const uint8_t *)t->dl_tensor.data + t->dl_tensor.byte_offset);
	return v;
}

/* params: the data of the captured tensors of the graph whose rows these are (param_data()): never c->prog->params, which are the tensors of the
 * graph that made the plan, and a plan is shared by the graphs of its structure (a backend without SK_BACKEND_CONST_PARAMS: the plan holds none of
 * them), so they were freed once that graph was (a read of freed memory in the first run of another graph; ASan, the split tests) */
Rows rows_of(const std::shared_ptr<Compiled> &c, const std::vector<StateRef> &st, const std::vector<const void *> &params, bool try_only = false)
{
	Rows rows;
	if (!c || !c->plan) return rows;
	if (c->be == &placer_rec) {
		std::vector<PlacedStage> ps;
		if (!placed_stages(c->plan, ps, try_only)) return rows;
		for (const PlacedStage &s : ps) {
			if (s.plan && s.be) plan_rows(s.be, s.plan, &s, rows);
			Row &r = rows[s.target];
			r.params.insert(s.params.begin(), s.params.end());
			r.device = s.device; r.phys = s.phys; r.total = s.total;
			r.placed = true;
			r.ew += s.w; r.es += s.s; r.ea += s.a + s.ws;
			r.state += s.s;
			if (!s.plan) { r.from_plan = false; r.weights += s.w; r.working += s.a + s.ws; r.temps_unknown = r.fixed_unknown = true; }
		}
	} else {
		plan_rows(c->be, c->plan, nullptr, rows);
		if (rows.size() == 1) rows.begin()->second.params.insert(params.begin(), params.end());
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

/* a job that waits for its lease: the project wakes it (lease_wake: its channel, and those of the calls it runs for) when a lease ends, memory is
 * freed or its time is up. The job clears `job` when it goes (under m), so a wake never touches a job that is gone */
struct WakeToken { std::mutex m; void *job = nullptr; };

struct Event { std::chrono::system_clock::time_point at; std::string text; };

struct Waiter {
	std::shared_ptr<WakeToken> tok;
	const sk_graph *g = nullptr;
	int rank = SK_RANK_NORMAL;
	uint64_t seq = 0;
	std::vector<std::string> phys;
	std::chrono::steady_clock::time_point since, deadline;
	std::string why;                           /* what it waits for, in words */
};

} // namespace

static uint64_t next_project_gen() { static std::atomic<uint64_t> n{0}; return ++n; }   /* (unique in the process: a project made at the address of one gone is new) */
struct sk_project {
	std::atomic<uint32_t> rc{1};
	std::atomic<uint64_t> gen{next_project_gen()};   /* (ternary round 6) its devices, settings or recipes changed: sk_project_graph() answers again */
	std::mutex mu;
	struct Dev { std::string target, phys; uint64_t total = 0, budget = 0, reserve = 0; double fraction = 0; int role = SK_ROLE_COMPUTE; };
	std::vector<Dev> devs;
	std::atomic<bool> budgets{false};
	std::map<const sk_graph *, Holder> holders;
	/* (archs round 9) graphs whose placement was made by Project::placement() before they ran: their compiled stages hold weights on the devices
	 * (a Generator places its step graph so at construction); project_resident() counts them with the holders */
	std::map<const sk_graph *, std::weak_ptr<Compiled>> placed;
	uint64_t leases = 0, refused = 0, waited = 0, evictions = 0;
	bool is_default = false;
	/* steps 5-6: turns per device (one running lease at a time, granted by rank, then first come), waiting leases, eviction */
	std::map<std::string, int> busy;           /* per physical device (host memory: per device, round 103): running leases */
	std::vector<Waiter> waiting;
	uint64_t seq = 0;
	double timeout = 30;                       /* seconds a lease waits (0: refused at once) */
	double hold = -1;                          /* the hold window, seconds: the device kept for a model between its runs (< 0: automatic) */
	std::string spill;                         /* the spill directory ("": none) */
	std::deque<Event> events;
	std::map<std::string, double> rate;        /* "<phys>|host" / "<phys>|spill": measured restore rate, bytes/s */
	std::map<std::string, uint64_t> spilled;   /* "<name>|<rank>|<phys>": bytes of a model's weights written to the spill directory, until they come back */
	struct Away { uint64_t bytes = 0; std::string phys; BackendRec *be = nullptr; uint64_t id = 0; bool giveback = false; };   /* id: the identity of the tensor moved (a new tensor at its address is not it) */
	std::map<const void *, Away> st_away;      /* step 7: state tensors moved to host memory (their next lease brings them back) */
	std::map<const void *, uint64_t> st_id;    /* the identity of the tensor a lease last bound at an address (what st_away records of it) */
	std::map<std::string, std::shared_ptr<ResCharges>> promoted;   /* (residency) per physical device: the bytes of host tensors made resident there (released as their storage is freed) */
	uint64_t state_moves = 0;
	/* step 8: graphs placed over several devices, arranged together (who gets the fast devices, by how often they run) */
	struct Target { std::string name, phys; uint64_t total = 0, cap = 0; bool host = false; };
	struct Member { std::string name; int rank = 1; uint64_t est = 0; std::vector<Target> ts; uint64_t seq = 0;
		std::shared_ptr<Prog> prog; std::vector<sk_scalar> scalars; std::vector<std::string> opts; };   /* (its program and options: the cost model's estimates) */
	std::map<const sk_graph *, Member> members;
	uint64_t member_seq = 0;
	std::map<std::string, double> hints;       /* runs per round, per model name (setRunsPerRound) */
	/* (round 99) the arrangement's window is the project's last ARR_WINDOW leases, counted by lease number, not seconds: what it decides
	 * depends on which models ran, never on how fast the machine was (a loaded machine let a 30 s window drop the early leases) */
	static constexpr uint64_t ARR_WINDOW = 256;
	std::map<std::pair<std::string, int>, std::deque<uint64_t>> run_times;   /* each model's leases (their numbers) among the last ARR_WINDOW */
	/* what a model was arranged to get of one fast device (arrange()): Fit (what is left of it fits next to the models before), Split (what is left of
	 * the budget), Swap (the whole budget when it runs; explain() says what came of it) or None (1 byte). The rest is what commit() applies and what
	 * a later arrangement keeps: the budget taken, what is still to place, the model's own memory there, the words */
	enum class Place { None, Fit, Split, Swap };
	struct Slot { Place how = Place::None; uint64_t cap = 1, take = 0, need = 0, ws = 0, work = 0; bool unused = false; std::string reason, decision; };
	struct Arr { std::map<std::string, uint64_t> caps; std::map<std::string, Slot> slot; std::string why; double score = 0; };
	/* everything arrange() reads: the members, the devices' caps, the hints, and per model in order what its runs changed (measured yet; the specialised program its estimate comes from) */
	typedef std::tuple<std::vector<std::tuple<std::string, int, uint64_t>>, std::vector<std::pair<std::string, uint64_t>>, std::map<std::string, double>, std::vector<std::tuple<std::pair<std::string, int>, bool, uint64_t>>> ArrKey;
	std::map<std::pair<std::string, int>, uint64_t> pushed;   /* per model: how often models were moved off to make room for it */
	std::map<std::pair<std::string, int>, std::deque<uint64_t>> switch_times;   /* a model's leases that followed another model's on its device */
	std::optional<std::pair<std::string, int>> last_model;   /* the model whose lease was granted last */
	struct Measured { double secs = 0; uint64_t n = 0; };
	std::map<std::pair<std::string, int>, Measured> run_s;   /* a model's seconds per run under the arrangement in force (cleared when it changes) */
	bool movable = false;                      /* step 8: models pinned to one device may be placed over the project's devices (every model) */
	std::set<std::string> movable_models;      /* ... these models */
	std::string cache_dir;                     /* step 9: the project's own cache (profile, learned memory, tune.json): "" the context's */
	/* step 10: the project folder */
	struct ModelRef { std::string path; int rank = SK_RANK_NORMAL; };
	std::map<std::string, ModelRef> models;    /* the models loaded by path (sk_project_add_model): what save() refers to */
	std::string folder;                        /* the folder it was opened from or saved to ("": none) */
	std::vector<std::string> notes;            /* what opening it found, in words (other devices or drivers) */
	/* round 60: the settings of the graphs it runs (sk_project_set_setting), with where each came from; the policy keys among them as "key=value"
	 * (graph_options() puts them before a graph's own) */
	struct Setting { std::string value, source; };
	std::map<std::string, Setting> settings;
	std::string devices_source;                /* where its devices came from ("": set one by one) */
	std::vector<std::string> policy;
	std::mutex set_mu;                         /* (settings, devices_source, policy: read while runs plan) */
	struct Recipe { std::string name; int rank = SK_RANK_NORMAL; std::map<std::string, std::string> kv, src; };
	std::map<const sk_graph *, Recipe> recipes;   /* sk_project_add(): by recipe (not held: a recipe that goes takes its entry with it) */
	~sk_project();
	std::map<std::pair<std::string, int>, Arr> arr;   /* the arrangement in force */
	std::vector<std::pair<std::string, int>> arr_order;
	std::optional<ArrKey> arr_made;            /* what it was made from: made again when that changes */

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
	bool scheduled() const { return !is_default; }   /* (the default project only counts, and checks budgets once some are set) */
	void event(const std::string &t) { events.push_back({ std::chrono::system_clock::now(), t }); if (events.size() > 200) events.pop_front(); }
};

namespace {

/* the default project: every device found, default settings; nothing changes it (round 60) */
/* Where the default project runs a graph that names no backend or device (round 97, Frode's rule): a GPU (a device whose backend says it is
 * one, sk_backend_device.kind; not a remote one: rpc://), the one with the most free memory (free_memory; the first found where none says or
 * they are equal; one card reached through two backends or APIs, as ggml-cuda:0 and ggml-vulkan:0 are, counts once, as the first of them by
 * its physical id), else the first CPU compute device of a backend other than the reference backend (ggml-cpu:0), else the reference backend,
 * which otherwise runs only where it is named. Chosen once, when first asked (the plugins are loaded by then); "backend:device", or "" for
 * the reference backend, and why in words. */
static std::mutex default_target_mu;
static std::string default_target_off;   /* sk_default_device_off()'s reason */

void default_device_off(const char *reason)
{
	std::lock_guard<std::mutex> l(default_target_mu);
	default_target_off = reason && *reason ? reason : "the binding turned it off";
}

/* (round 99) the default device of a deterministic recipe: chosen by what does not change from process to process: the GPU with the most memory
 * (not the most free memory), the first found on a tie; else as default_target() */
static std::string default_target_stable();

/* (a device of another machine, remote_phys(): never a default; a placement uses it where it is named or allowed) */

/* (cleanup 8b) the choice above among the devices of one backend (be: its name; "": every backend but the reference backend), whatever
 * sk_default_device_off() said: a device's mark in sk_devices() (is_default), and default_target()'s choice. Chosen once per backend, when
 * first asked; the caller holds default_target_mu */
static const std::pair<std::string, std::string> &pick_target_locked(const std::string &only)
{
	static std::map<std::string, std::pair<std::string, std::string>> done;
	auto f = done.find(only);
	if (f != done.end() && !(f->second.first.size() && target_unavailable(f->second.first))) return f->second;
	std::pair<std::string, std::string> &t = done[only];
	std::string gpu, cpu;
	uint64_t gpu_free = 0;
	size_t ngpu = 0;
	std::set<std::string> cards;
	for (size_t i = 0; i < backend_count(); i++) {
		BackendRec *be = backend_at(i);
		const sk_backend_device *ds = nullptr;
		size_t n = 0;
		if (be == &placer_rec || be->name == "reference" || (!only.empty() && be->name != only) || !be->b.devices || backend_devices(be, &ds, &n) != SK_OK) { clear_error(); continue; }
		for (size_t k = 0; k < n; k++) {
			if (!ds[k].name || remote_phys(ds[k].physical_id) || (ds[k].flags & SK_DEVICE_UNAVAILABLE)) continue;
			std::string full = be->name + ":" + ds[k].name;
			if (ds[k].kind == SK_DEVICE_KIND_GPU) {
				if (ds[k].physical_id && *ds[k].physical_id && !cards.insert(ds[k].physical_id).second) continue;
				ngpu++;
				if (gpu.empty() || ds[k].free_memory > gpu_free) { gpu = full; gpu_free = ds[k].free_memory; }
			} else if (ds[k].kind == SK_DEVICE_KIND_CPU && cpu.empty()) cpu = full;
		}
	}
	if (!gpu.empty()) t = { gpu, ngpu == 1 ? std::string("the GPU found")
		: gpu_free ? "the GPU with the most free memory (" + std::to_string(gpu_free >> 20) + " MiB) of " + std::to_string(ngpu)
		: "the first of " + std::to_string(ngpu) + " GPUs found (their free memory is not known)" };
	else if (!cpu.empty()) t = { cpu, "no GPU was found; the CPU device of a backend other than the reference backend" };
	else t = { "", "no GPU and no CPU device of another backend was found" };
	return t;
}

static const std::pair<std::string, std::string> &default_target()
{
	static bool done;
	static std::pair<std::string, std::string> t;
	std::lock_guard<std::mutex> l(default_target_mu);
	if (done && !(t.first.size() && target_unavailable(t.first))) return t;
	done = true;
	if (!default_target_off.empty()) { t = { "", default_target_off }; return t; }
	t = pick_target_locked("");
	return t;
}

static std::string default_target_stable()
{
	{ std::lock_guard<std::mutex> l(default_target_mu); if (!default_target_off.empty()) return ""; }
	std::string gpu;
	uint64_t mem = 0;
	for (size_t i = 0; i < backend_count(); i++) {
		BackendRec *be = backend_at(i);
		const sk_backend_device *ds = nullptr;
		size_t n = 0;
		if (be == &placer_rec || be->name == "reference" || !be->b.devices || backend_devices(be, &ds, &n) != SK_OK) { clear_error(); continue; }
		for (size_t k = 0; k < n; k++)
			if (ds[k].name && ds[k].kind == SK_DEVICE_KIND_GPU && !remote_phys(ds[k].physical_id) && !(ds[k].flags & SK_DEVICE_UNAVAILABLE) && (gpu.empty() || ds[k].memory_bytes > mem)) { gpu = be->name + ":" + ds[k].name; mem = ds[k].memory_bytes; }
	}
	return gpu.empty() ? default_target().first : gpu;
}

} // namespace

/* (cleanup 8b) the device the core picks for backend be ("ggml:ggml-cuda:0"; "": none): sk_device_info.is_default */
std::string sk::default_device_of(const std::string &be)
{
	std::lock_guard<std::mutex> l(default_target_mu);
	return pick_target_locked(be).first;
}

namespace {

/* the first CPU device of backend be ("ggml:ggml-cpu:0"), or "" */
static std::string cpu_device_of(const std::string &be)
{
	for (size_t i = 0; i < backend_count(); i++) {
		BackendRec *r = backend_at(i);
		const sk_backend_device *ds = nullptr;
		size_t n = 0;
		if (r->name != be || !r->b.devices || backend_devices(r, &ds, &n) != SK_OK) { clear_error(); continue; }
		for (size_t k = 0; k < n; k++) if (ds[k].name && ds[k].kind == SK_DEVICE_KIND_CPU) return be + ":" + ds[k].name;
	}
	return "";
}

sk_project *default_project()
{
	static sk_project *p = [] { sk_project *x = new sk_project; x->is_default = true; return x; }();
	return p;
}

/* ---- the timer of waiting leases: wakes each at its deadline ---- */

/* (never destroyed: the thread may still wait while the process exits, and static destructors would free what it uses) */
struct Timers {
	std::mutex mu;
	std::condition_variable cv;
	std::multimap<std::chrono::steady_clock::time_point, std::weak_ptr<WakeToken>> at;
	bool started = false;
};
Timers &timers_() { static Timers *t = new Timers; return *t; }

void wake(const std::shared_ptr<WakeToken> &t)
{
	std::lock_guard<std::mutex> l(t->m);
	if (t->job && sk::lease_wake) sk::lease_wake(t->job);
}

void timer_add(std::chrono::steady_clock::time_point at, const std::shared_ptr<WakeToken> &t)
{
	Timers &T = timers_();
	std::lock_guard<std::mutex> l(T.mu);
	T.at.emplace(at, t);
	if (!T.started) {
		T.started = true;
		std::thread([&T] {
			std::unique_lock<std::mutex> l(T.mu);
			for (;;) {
				if (T.at.empty()) { T.cv.wait(l); continue; }
				auto first = T.at.begin()->first;
				if (std::chrono::steady_clock::now() < first) { T.cv.wait_until(l, first); continue; }
				std::vector<std::shared_ptr<WakeToken>> due;
				while (!T.at.empty() && T.at.begin()->first <= std::chrono::steady_clock::now()) {
					if (auto x = T.at.begin()->second.lock()) due.push_back(x);
					T.at.erase(T.at.begin());
				}
				l.unlock();
				for (auto &x : due) wake(x);
				l.lock();
			}
		}).detach();
	}
	T.cv.notify_one();
}

/* wakes every waiting lease of p (each looks again; the order is kept by rank and arrival); not under p->mu */
void wake_all(sk_project *p)
{
	std::vector<std::shared_ptr<WakeToken>> ts;
	{
		std::lock_guard<std::mutex> l(p->mu);
		for (auto &w : p->waiting) ts.push_back(w.tok);
	}
	for (auto &t : ts) wake(t);
}

/* the holders' rows made again (after their weights moved). Plugins are asked without the project's lock held: a backend's completion thread
 * gives leases back under its own locks */
void refresh(sk_project *p)
{
	struct Todo { const sk_graph *g; std::shared_ptr<Compiled> c; std::vector<StateRef> st; std::vector<const void *> params; };
	std::vector<Todo> todo;
	{
		std::lock_guard<std::mutex> l(p->mu);
		for (auto &h : p->holders) todo.push_back({ h.first, h.second.c.lock(), h.second.st, h.second.params });
	}
	std::vector<Rows> made;
	for (auto &t : todo) made.push_back(rows_of(t.c, t.st, t.params));
	std::lock_guard<std::mutex> l(p->mu);
	for (size_t i = 0; i < todo.size(); i++) {
		auto it = p->holders.find(todo[i].g);
		if (it == p->holders.end() || it->second.c.lock() != todo[i].c) continue;
		it->second.rows = std::move(made[i]);
		it->second.ckey = todo[i].c;
	}
}

/* what the holders other than `self` hold on a physical device together: weights (resident buffers, each once), state (each tensor once), working
 * memory (the largest: a device's plans share it), and per holder name what it holds there (for messages); p->mu held */
struct Held { uint64_t weights = 0, state = 0, working = 0, running = 0; std::map<uint64_t, uint64_t> ids; std::map<const void *, uint64_t> st;
	struct Who { std::string name; int rank; int running; uint64_t weights = 0, state = 0, working = 0; bool resident = true; };
	std::vector<Who> who; };

static size_t residency_mark_giveback_locked(sk_project *p)
{
	size_t live = 0;
	for (auto &d : p->promoted) {
		std::lock_guard<std::mutex> ll(d.second->mu);
		for (auto &w : d.second->v) if (auto c = w.lock()) if (c->alive) {
			if (!c->give_back.exchange(true)) {   /* (a graph's state row that names it no longer counts it: it is on its way to the host. The mark is the tensor's, by the identity the last lease bound there: a new tensor at the address is not it; compiler round 4, residency_giveback_address.phpt) */
				sk_project::Away a; a.bytes = c->bytes; a.phys = d.first; a.giveback = true;
				auto i = p->st_id.find(c->key); a.id = i != p->st_id.end() ? i->second : 0;
				p->st_away[c->key] = a;
			}
			live++;
		}
	}
	return live;
}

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
			if (e.second.running) h.running += r.wbytes() + r.working;
			if (r.resident) {
				if (r.ids.empty()) { h.weights += r.weights; w.weights += r.weights; }
				for (auto &i : r.ids) {   /* (a buffer once; ternary round 9: the larger of the parts graphs read of it) */
					uint64_t &b = h.ids[i.first];
					if (i.second > b) { h.weights += i.second - b; w.weights += i.second - b; b = i.second; }
				}
			} else w.resident = false;
			for (auto &s : r.st) if (!h.st.count(s.first) && !p->st_away.count(s.first)) { h.st[s.first] = s.second; h.state += s.second; w.state += s.second; }
			if (r.placed) { h.state += r.state; w.state += r.state; }
			if (!e.second.c.expired()) {   /* (working memory is its plan's: a plan that is gone holds none, whatever its rows said when they were made) */
				h.working = std::max(h.working, r.working);
				w.working = std::max(w.working, r.working);
			}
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

std::string row_json(const Row &r, bool with_fixed = true)
{
	char b[512];
	snprintf(b, sizeof b, "{\"device\":\"%s\",\"physical\":\"%s\",\"weights\":%" PRIu64 ",\"state\":%" PRIu64 ",\"working\":%" PRIu64 ",\"total\":%" PRIu64
		",\"source\":\"%s\",\"plan_memory\":%" PRIu64 ",\"resident\":%s", esc(r.device).c_str(), esc(r.phys).c_str(), r.weights, r.state, r.working,
		r.weights + r.state + r.working, r.from_plan ? "plan" : "estimate", r.plan_memory, r.resident ? "true" : "false");
	std::string s = b;
	uint64_t kept = 0;
	for (auto &x : r.host) kept += x.second;
	s += ",\"kept_in_host\":" + std::to_string(kept);
	s += ",\"temporaries\":" + (r.temps_unknown ? std::string("null") : std::to_string(r.temps));   /* (cleanup 3) */
	if (with_fixed) s += ",\"fixed\":" + (r.fixed_unknown ? std::string("null") : std::to_string(r.fixed));
	if (r.placed) {
		snprintf(b, sizeof b, ",\"estimate\":{\"weights\":%" PRIu64 ",\"state\":%" PRIu64 ",\"activations\":%" PRIu64 "}", r.ew, r.es, r.ea);
		s += b;
	}
	return s + "}";
}

sk_project *project_of(const sk_graph *g) { return g->project ? g->project : default_project(); }


/* the compiled plans of a holder on a physical device (a placed graph: its stages there) */
std::vector<std::pair<BackendRec *, void *>> plans_on(const std::shared_ptr<Compiled> &c, const std::string &phys)
{
	std::vector<std::pair<BackendRec *, void *>> ps;
	if (!c || !c->plan) return ps;
	if (c->be == &placer_rec) {
		std::vector<PlacedStage> st;
		placed_stages(c->plan, st);
		for (auto &s : st) if (s.plan && s.be && (phys.empty() || s.phys == phys)) ps.push_back({ s.be, s.plan });
	} else ps.push_back({ c->be, c->plan });
	return ps;
}

/* ---- eviction (docs/design/project.md, section 2) ---- */

/* a model that could give room on a device: the holders of one name and rank, none of them running, with weights there that the leasing graph does
 * not share */
struct Candidate {
	std::string name;
	int rank = 0;
	std::vector<const sk_graph *> gs;
	uint64_t bytes = 0, drop = 0;              /* its weights there, and of them those read again from a file */
	uint64_t frees = 0;                        /* what moving them off frees there (unified memory: only what leaves memory altogether) */
	int where = SK_RESIDE_DROP;
	double cost = -1;                          /* seconds to bring them back (-1: not measured on this device yet) */
	std::chrono::steady_clock::time_point used{};
};

/* p->mu held */
std::vector<Candidate> candidates(sk_project *p, const std::string &phys, const sk_graph *self, const Rows &mine)
{
	std::set<uint64_t> my_ids;
	for (auto &e : mine) for (auto &i : e.second.ids) my_ids.insert(i.first);
	std::map<std::pair<std::string, int>, Candidate> by;
	std::set<std::pair<std::string, int>> out;   /* running, or sharing the leasing graph's weights, or the leasing graph's own model */
	auto si = p->holders.find(self);
	if (si != p->holders.end()) out.insert({ si->second.name, si->second.rank });
	for (auto &e : p->holders) {
		if (e.first == self) continue;
		auto k = std::make_pair(e.second.name, e.second.rank);
		if (e.second.running) { out.insert(k); continue; }
		for (auto &rr : e.second.rows) {
			const Row &r = rr.second;
			if (r.phys != phys || !r.resident || r.ids.empty()) continue;
			for (auto &i : r.ids) if (my_ids.count(i.first)) out.insert(k);
			Candidate &c = by[k];
			c.name = k.first; c.rank = k.second;
			if (std::find(c.gs.begin(), c.gs.end(), e.first) == c.gs.end()) c.gs.push_back(e.first);
			c.used = std::max(c.used, e.second.used);
		}
	}
	/* host memory for what is kept there (the overflow device's budget, if the project gives one) */
	uint64_t host_cap = p->cap("host"), host_used = 0;
	if (host_cap != UINT64_MAX) {
		Held hh = held_on(p, "host", nullptr);
		host_used = hh.weights + hh.state;
		for (auto &e : p->holders) for (auto &rr : e.second.rows) for (auto &x : rr.second.host) host_used += x.second;
	}
	bool unified = phys == "host";
	std::vector<Candidate> v;
	for (auto &kc : by) {
		if (out.count(kc.first)) continue;
		Candidate c = kc.second;
		std::set<uint64_t> seen;
		for (auto *g : c.gs)
			for (auto &rr : p->holders[g].rows)
				for (auto &i : rr.second.ids) if (rr.second.phys == phys && seen.insert(i.first).second) {
					c.bytes += i.second;
					auto d = rr.second.drop.find(i.first);
					c.drop += d == rr.second.drop.end() ? 0 : std::min(d->second, i.second);
				}
		uint64_t kept = c.bytes - c.drop;   /* what would stay in host memory */
		if (unified) { c.where = p->spill.empty() ? SK_RESIDE_DROP : SK_RESIDE_SPILL; c.frees = p->spill.empty() ? c.drop : c.bytes; }
		else if (host_cap != UINT64_MAX && host_used + kept > host_cap) {
			if (p->spill.empty()) continue;   /* (no room in host memory, nowhere to spill to) */
			c.where = SK_RESIDE_SPILL; c.frees = c.bytes;
		} else { c.where = SK_RESIDE_DROP; c.frees = c.bytes; }
		if (!c.frees) continue;
		auto rh = p->rate.find(phys + "|host"), rs = p->rate.find(phys + "|spill");
		double sh = rh == p->rate.end() ? 0 : rh->second, ss = rs == p->rate.end() ? 0 : rs->second;
		uint64_t from_disk = c.where == SK_RESIDE_SPILL ? kept : 0;
		if (sh > 0 && (from_disk == 0 || ss > 0)) c.cost = (double)(c.bytes - from_disk) / sh + (from_disk ? (double)from_disk / ss : 0);
		v.push_back(c);
	}
	/* lowest rank first; then the cheapest to bring back (what goes to the spill directory last, as it costs a disk write now and a read later; by
	 * measured seconds where measured, else by bytes); then the least recently used */
	std::sort(v.begin(), v.end(), [](const Candidate &a, const Candidate &b) {
		if (a.rank != b.rank) return a.rank < b.rank;
		bool sa = a.where == SK_RESIDE_SPILL, sb = b.where == SK_RESIDE_SPILL;
		if (sa != sb) return sb;
		if (a.cost >= 0 && b.cost >= 0 && a.cost != b.cost) return a.cost < b.cost;
		if ((a.cost < 0 || b.cost < 0) && a.bytes != b.bytes) return a.bytes < b.bytes;
		return a.used < b.used;
	});
	return v;
}

std::string secs(double s) { char b[32]; snprintf(b, sizeof b, s < 0.1 ? "%.3f s" : "%.2f s", s); return b; }

/* moves a candidate's weights off a device (not under p->mu); records what moved and why */
void evict(sk_project *p, const Candidate &c, const std::string &phys, const std::string &device, const std::string &for_whom, int for_rank, uint64_t short_by)
{
	std::vector<std::shared_ptr<Compiled>> cs;
	{
		std::lock_guard<std::mutex> l(p->mu);
		for (auto *g : c.gs) { auto it = p->holders.find(g); if (it != p->holders.end()) if (auto x = it->second.c.lock()) cs.push_back(x); }
	}
	auto t0 = std::chrono::steady_clock::now();
	for (auto &x : cs)
		for (auto &pl : plans_on(x, phys))
			if (has_reside(pl.first)) pl.first->b.plan_reside(pl.first->b.state, pl.second, c.where, p->spill.c_str());
	double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
	clear_error();
	refresh(p);
	std::string where = c.where == SK_RESIDE_SPILL ? (c.drop ? gb(c.drop) + " dropped (read again from its file), " + gb(c.bytes - c.drop) + " written to the spill directory" : gb(c.bytes) + " written to the spill directory")
		: c.drop == c.bytes ? "dropped (read again from its file)" : c.drop ? gb(c.drop) + " dropped (read again from its file), " + gb(c.bytes - c.drop) + " kept in host memory" : "kept in host memory";
	std::string msg = "moved '" + c.name + "' (" + rank_name(c.rank) + ", idle) off " + device + ": " + gb(c.bytes) + " of weights, " + where + ", in " + secs(took)
		+ ", to make room for '" + for_whom + "' (" + rank_name(for_rank) + ", " + gb(short_by) + " short). Bringing it back: "
		+ (c.cost >= 0 ? "about " + secs(c.cost) : std::string("not measured on this device yet")) + ".";
	if (phys == "host" && c.where != SK_RESIDE_SPILL) msg += " This device shares host memory: only what is read again from a file left memory (" + gb(c.frees) + ").";
	std::lock_guard<std::mutex> l(p->mu);
	p->evictions++;
	p->pushed[{ for_whom, for_rank }]++;
	if (c.where == SK_RESIDE_SPILL && c.bytes > c.drop) p->spilled[c.name + "|" + std::to_string(c.rank) + "|" + phys] = c.bytes - c.drop;
	p->event(msg);
}

bool has_tensor_reside(const BackendRec *be) { return be && be->b.struct_size >= offsetof(sk_backend, tensor_reside) + sizeof be->b.tensor_reside && be->b.tensor_reside; }

/* step 7: the state of an idle model of a lower rank than the leasing graph's (KV caches, slot pools), to move to host memory when moving
 * weights off was not enough */
struct StateMove {
	std::string name;
	int rank = 0;
	uint64_t bytes = 0;
	std::vector<std::pair<const void *, BackendRec *>> keys;
};

/* p->mu held */
StateMove state_candidate(sk_project *p, const std::string &phys, const sk_graph *self, const Row &need, int rank)
{
	if (phys == "host") return StateMove();   /* (unified memory: moving to host memory frees nothing) */
	std::set<std::pair<std::string, int>> out;
	for (auto &e : p->holders) if (e.second.running) out.insert({ e.second.name, e.second.rank });
	std::map<std::pair<std::string, int>, StateMove> by;
	std::map<std::pair<std::string, int>, std::chrono::steady_clock::time_point> used;
	std::set<const void *> seen;
	for (auto &e : p->holders) {
		auto k = std::make_pair(e.second.name, e.second.rank);
		if (e.first == self || e.second.rank >= rank || out.count(k)) continue;
		for (auto &rr : e.second.rows) {
			const Row &r = rr.second;
			if (r.phys != phys) continue;
			BackendRec *be = backend_find(rr.first.substr(0, rr.first.find(':')).c_str());
			if (!has_tensor_reside(be)) continue;
			for (auto &x : r.st) {
				if (need.st.count(x.first) || p->st_away.count(x.first) || !seen.insert(x.first).second) continue;
				StateMove &m = by[k];
				m.name = k.first; m.rank = k.second;
				m.bytes += x.second;
				m.keys.push_back({ x.first, be });
			}
			used[k] = std::max(used[k], e.second.used);
		}
	}
	uint64_t host_cap = p->cap("host"), host_used = 0;
	if (host_cap != UINT64_MAX) {
		Held hh = held_on(p, "host", nullptr);
		host_used = hh.weights + hh.state;
		for (auto &a : p->st_away) host_used += a.second.bytes;
	}
	StateMove best;
	std::pair<std::string, int> bk;
	for (auto &m : by) {
		if (!m.second.bytes || (host_cap != UINT64_MAX && host_used + m.second.bytes > host_cap)) continue;
		if (best.bytes == 0 || m.second.rank < best.rank || (m.second.rank == best.rank && used[m.first] < used[bk])) { best = m.second; bk = m.first; }
	}
	return best;
}

/* moves a model's idle state to host memory (not under p->mu); records it */
void move_state(sk_project *p, const StateMove &m, const std::string &phys, const std::string &device, const std::string &for_whom, int for_rank, uint64_t short_by)
{
	auto t0 = std::chrono::steady_clock::now();
	uint64_t moved = 0;
	std::vector<std::pair<const void *, sk_project::Away>> done;
	for (auto &k : m.keys) {
		uint64_t n = 0;
		if (k.second->b.tensor_reside(k.second->b.state, k.first, SK_RESIDE_HOST, &n) == SK_OK && n) { moved += n; done.push_back({ k.first, { n, phys, k.second } }); }
	}
	clear_error();
	double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
	std::lock_guard<std::mutex> l(p->mu);
	for (auto &d : done) { auto i = p->st_id.find(d.first); d.second.id = i != p->st_id.end() ? i->second : 0; p->st_away[d.first] = d.second; }
	p->state_moves++;
	p->event("moved the state of '" + m.name + "' (" + rank_name(m.rank) + ", idle) off " + device + " to host memory: " + gb(moved) + " (its KV caches, slot pools or recurrent states), in "
		+ secs(took) + ", to make room for '" + for_whom + "' (" + rank_name(for_rank) + ", " + gb(short_by) + " short; moving weights off was not enough). Its next run brings it back.");
}

} // namespace

namespace sk {

static void arrange(sk_project *p);   /* (below) */
std::string project_graph_name(const sk_graph *g) { return graph_name(g); }   /* (for the compile hint: graph_name is in this file's unnamed namespace) */

void (*lease_wake)(void *job) = nullptr;

/* turns, budgets, eviction and waiting around one run (docs/design/project.md, sections 2 and 4) */
sk_status lease_begin(sk_graph *g, RunPrep &rp, Lease &lease, void *job, std::shared_ptr<void> *token, bool *wait)
{
	*wait = false;
	std::vector<StateRef> st;
	for (const DLManagedTensorVersioned *t : rp.ins) {
		if (!t) continue;
		const DLTensor &d = t->dl_tensor;
		uint64_t n = 1;
		for (int i = 0; i < d.ndim; i++) n *= (uint64_t)d.shape[i];
		st.push_back({ (const char *)d.data + d.byte_offset, (n * d.dtype.bits * std::max<uint16_t>(d.dtype.lanes, 1) + 7) / 8, d.device, residency_identity(t) });
	}
	std::vector<const void *> pd = param_data(rp.params);   /* (this graph's: rp.params) */
	{
		std::lock_guard<std::mutex> l(g->last_mu);
		g->last_c = rp.c;
		g->last_state = st;
		g->last_params = pd;
	}
	sk_project *p = project_of(g);
	bool check = p->budgets.load(), sched = p->scheduled();
	Rows mine;
	if (check || sched) mine = rows_of(rp.c, st, pd);   /* (without the project's lock: see refresh()) */
	std::vector<std::string> D, T;                 /* its physical devices (memory), and what it takes turns on */
	for (auto &e : mine) if (std::find(D.begin(), D.end(), e.second.phys) == D.end()) D.push_back(e.second.phys);
	/* (round 103) turns per physical device, except host memory: there per device. A GPU of unified memory and the CPU are one physical device
	 * ("host") but compute apart, and the two stages of a pipeline there (ggml-metal, ggml-cpu) took turns, never computing at the same time (a
	 * Mac: 72 rows a second against 147). Two targets of one card (its memory its own) still take turns */
	auto turn_of = [](const Row &r) { return r.phys == "host" ? r.device : r.phys; };
	for (auto &e : mine) if (std::find(T.begin(), T.end(), turn_of(e.second)) == T.end()) T.push_back(turn_of(e.second));
	using Clock = std::chrono::steady_clock;
	using WaitIt = std::vector<Waiter>::iterator;
	/* what a round of looking comes to */
	struct Verdict {
		enum { Grant, Wait, Evict, MoveState, Refuse } k = Grant;
		std::string why;                          /* Wait: what for */
		Clock::time_point hold_until{};           /* Wait: the end of the hold it waits for (a timer) */
		Candidate cand; StateMove sm;             /* Evict, MoveState: what makes room, on which device, by how much */
		std::string phys, device;
		uint64_t over = 0;
		std::string msg, detail;                  /* Refuse */
	};
	/* p->mu held. Its turn (the device is free, and no lease of a higher rank, or of its rank and earlier, waits for it, and no graph of a higher
	 * rank that runs again and again (a chat generating) is between two of its runs: the device is kept for it for twice its usual gap (at most
	 * 50 ms). An explicit hold window (sk_project_set_hold_window) keeps it that long after any model's run, against models of its rank or lower,
	 * and the model's own next run in that window goes before the leases waiting there. Either way it is kept for the model that ran there
	 * last: another model's lease since ends the window); then memory: what it needs on each device next to what the others hold, against the
	 * budget, idle models' weights moved off to make room */
	auto evaluate = [&](Holder &h, WaitIt me, std::unique_lock<std::mutex> &) {
		Verdict v;
		int rank = h.rank;
		uint64_t myseq = me != p->waiting.end() ? me->seq : UINT64_MAX;
		auto now0 = Clock::now();
		bool kept_for_me = false;
		if (sched)
			for (auto &o : p->holders) {
				bool mine_ = o.second.name == h.name && o.second.rank == rank;
				if (o.first == g || o.second.running || !o.second.ended) continue;
				if (p->hold >= 0 ? o.second.rank < rank : (mine_ || o.second.rank <= rank || !o.second.gap)) continue;
				bool shares = false;
				for (auto &r : o.second.rows) if (std::find(T.begin(), T.end(), turn_of(r.second)) != T.end()) shares = true;
				if (!shares) continue;
				double win = p->hold >= 0 ? p->hold : std::min(0.05, std::max(0.0005, 2 * *o.second.gap));
				auto until = *o.second.ended + std::chrono::microseconds((int64_t)(win * 1e6));
				if (now0 >= until) continue;
				bool superseded = false;   /* (the device is kept for the model that ran there last: another model's lease since ends the window) */
				for (auto &x : p->holders) {
					if (x.second.name == o.second.name && x.second.rank == o.second.rank) continue;
					if (x.second.used <= *o.second.ended) continue;
					for (auto &r : x.second.rows) if (std::find(T.begin(), T.end(), turn_of(r.second)) != T.end()) superseded = true;
				}
				if (superseded) continue;
				if (mine_) { kept_for_me = true; continue; }
				if (until > v.hold_until) {
					v.hold_until = until;
					v.why = "its turn: the device is kept for '" + o.second.name + "' (" + rank_name(o.second.rank) + ") between its runs";
					v.k = Verdict::Wait;
				}
			}
		if (sched && v.why.empty())
			for (const std::string &d : T) {
				bool ahead = false;
				for (const Waiter &w : p->waiting)
					if (w.seq != myseq && std::find(w.phys.begin(), w.phys.end(), d) != w.phys.end() && (w.rank > rank || (w.rank == rank && w.seq < myseq && !kept_for_me))) ahead = true;   /* (in its own model's window: before those of its rank) */
				int depth = 1;   /* (round 104: a device that queues runs itself takes several) */
				std::string why_dev;
				for (auto &e : mine) if (turn_of(e.second) == d) { depth = std::max(depth, in_flight_of(e.second.device)); why_dev = e.second.device; }
				if (p->busy[d] >= depth || ahead) {
					v.why = "its turn on " + (why_dev.empty() ? d : why_dev);
					v.k = Verdict::Wait;
					return v;
				}
			}
		if (!v.why.empty() || !check) return v;
		std::map<std::string, Row> need;
		for (auto &e : mine) {
			Row &n = need[e.second.phys];
			if (n.device.empty()) n.device = e.second.device;
			n.phys = e.second.phys;
			n.weights += e.second.ids.empty() ? e.second.weights : 0;
			for (auto &i : e.second.ids) n.ids[i.first] = std::max(n.ids[i.first], i.second);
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
			/* (memory limits are guidance) the budget is checked against what stays: weights and state. Working memory is temporary, so a model whose
			 * weights and state fit is let run (it may go over the budget while it runs, and is released after: held_on / release_working) */
			const uint64_t stable = o.weights + w_new + o.state + s_new;
			if (stable <= cap) continue;
			v.phys = e.first; v.device = e.second.device; v.over = stable - cap;
			std::vector<Candidate> cs = w + s <= cap ? candidates(p, e.first, g, mine) : std::vector<Candidate>();
			if (!cs.empty()) { v.k = Verdict::Evict; v.cand = cs[0]; return v; }   /* the first in the order makes room; then everything is looked at again */
			if (w + s <= cap) {   /* rule 6: an idle lower-ranked model's state to host memory */
				v.sm = state_candidate(p, e.first, g, e.second, rank);
				if (v.sm.bytes) { v.k = Verdict::MoveState; return v; }
			}
			if (w + s <= cap && o.running) {   /* what a running graph holds is free to move once its run ends */
				v.k = Verdict::Wait;
				v.why = gb(stable - cap) + " more on " + e.second.device;
				return v;
			}
			residency_mark_giveback_locked(p);   /* (tensors made resident on the device come back to the host: the owner is asked, and the call that is refused here is made again on its thread) */
			const std::string &name = h.name;
			v.k = Verdict::Refuse;
			v.msg = "'" + name + "' does not fit on " + e.second.device + " in this project: it keeps " + gb(w + s)
				+ " there (weights " + gb(w) + (s ? ", state " + gb(s) : std::string()) + "; working memory, " + gb(e.second.working) + ", is temporary and not counted), and the project allows "
				+ gb(cap) + " there, ";
			if (o.who.empty() || w + s > cap) v.msg += o.who.empty() ? "so it does not fit even alone. Give the project more of " + e.second.device + " (Project::setBudget()), or run it on a device with more memory."
				: "so it does not fit even with every other model's weights moved off. Give the project more of " + e.second.device + " (Project::setBudget()), or run it on a device with more memory.";
			else v.msg += "of which " + gb(held) + " is held by " + held_words(o) + ", and none of it can be moved off: what is held is state (a sequence's KV cache, optimizer moments), weights that '" + name
				+ "' shares, or weights with nowhere to go (host memory full and no spill directory). To make room: give the project more of " + e.second.device
				+ " (Project::setBudget()), let go of a model you no longer use (unset it so its graphs are released), give the project a spill directory, or run '"
				+ name + "' on another device.";
			char b[512];
			snprintf(b, sizeof b, "{\"device\":\"%s\",\"physical\":\"%s\",\"graph\":\"%s\",\"budget\":%" PRIu64 ",\"needs\":{\"weights\":%" PRIu64 ",\"state\":%" PRIu64 ",\"working\":%" PRIu64 ",\"total\":%" PRIu64 "},\"held\":",
				esc(e.second.device).c_str(), esc(e.first).c_str(), esc(name).c_str(), cap, w, s, e.second.working, w + s + e.second.working);
			v.detail = b + held_json(o) + "}";
			return v;
		}
		return v;
	};
	/* the one way out of a refusal: it leaves the queue, a holder made for this run is dropped (a refused run holds nothing), p->mu is released and
	 * the others look again. With drop_weights, what compile put on the device for this run is given back first (the next run brings it back) */
	auto finish = [&](std::unique_lock<std::mutex> &l, std::map<const sk_graph *, Holder>::iterator it, bool fresh_holder, WaitIt me, bool drop_weights) {
		bool shared = false;   /* its weights also another holder's: they stay */
		if (drop_weights) for (auto &x : p->holders) if (x.first != g) for (auto &rr : x.second.rows) for (auto &e : mine) for (auto &i : e.second.ids) if (rr.second.ids.count(i.first)) shared = true;
		if (me != p->waiting.end()) p->waiting.erase(me);
		if (fresh_holder) p->holders.erase(it);
		l.unlock();
		if (drop_weights && !shared && rp.c->be != &placer_rec && has_reside(rp.c->be)) { rp.c->be->b.plan_reside(rp.c->be->b.state, rp.c->plan, SK_RESIDE_DROP, nullptr); refresh(p); }
		wake_all(p);
	};
	/* granted, p->mu held (released on the way): its bookkeeping, and what it needs brought back before it runs */
	auto after_grant = [&](std::unique_lock<std::mutex> &l, Holder &h, WaitIt me) {
		int rank = h.rank;
		auto requested = me != p->waiting.end() ? me->since : Clock::now();
		if (me != p->waiting.end()) {
			double waited = std::chrono::duration<double>(Clock::now() - me->since).count();
			if (waited >= 0.5) p->event("'" + h.name + "' (" + rank_name(rank) + ") waited " + secs(waited) + " for " + me->why);
			p->waiting.erase(me);
		}
		const bool new_plan = !same_plan_as(h.ckey, rp.c);
		h.c = rp.c;
		h.st = st;
		h.params = pd;
		h.used = Clock::now();
		if (h.ended) {   /* its usual gap between runs (gaps of a second or more: it paused) */
			double gp = std::chrono::duration<double>(requested - *h.ended).count();
			if (gp < 1) h.gap = h.gap ? 0.7 * *h.gap + 0.3 * gp : gp;
			else h.gap.reset();
		}
		bool away = false;
		if (check || sched) { for (auto &e : mine) if (!e.second.resident) away = true; h.rows = std::move(mine); h.ckey = rp.c; }
		else if (new_plan) h.ckey = rp.c;
		if (new_plan) arrange(p);   /* (a graph of it has a plan now: its specialised program is what the arrangement estimates from) */
		h.running++;
		h.runs++;
		p->leases++;
		if (sched) {
			auto &q = p->run_times[{ h.name, h.rank }];
			uint64_t nowr = p->leases;
			q.push_back(nowr);
			while (!q.empty() && nowr - q.front() >= sk_project::ARR_WINDOW) q.pop_front();
			std::pair<std::string, int> me_k{ h.name, h.rank };
			if (p->last_model && *p->last_model != me_k) {   /* a lease that follows another model's (anywhere in the project: models that take turns would swap at each) */
				auto &w = p->switch_times[me_k];
				w.push_back(nowr);
				while (!w.empty() && nowr - w.front() >= sk_project::ARR_WINDOW) w.pop_front();
			}
			p->last_model = me_k;
		}
		lease.p = p;
		lease.phys.clear();
		lease.turn = sched;
		if (sched) for (const std::string &d : T) { p->busy[d]++; lease.phys.push_back(d); }
		sk_project_retain(p);
		std::vector<std::pair<const void *, sk_project::Away>> back;   /* its state that was moved to host memory: back now */
		for (const StateRef &x : st) {
			p->st_id[x.data] = x.id;
			auto a = p->st_away.find(x.data);
			if (a == p->st_away.end()) continue;
			if (a->second.id != x.id) { p->st_away.erase(a); continue; }   /* (another tensor at the address of one moved off, which is gone: nothing of it to bring back; residency_giveback_address.phpt) */
			if (a->second.giveback) {}   /* (a promoted tensor its owner was asked to give back: the owner moves it, nothing here) */
			else if (!a->second.be) p->event("internal error: a mark of state moved off with no backend to bring it back, at " + std::to_string((uintptr_t)x.data) + ": dropped");   /* (none is made: reported, not hidden) */
			else back.push_back(*a);
			p->st_away.erase(a);
		}
		std::string myname = h.name;
		std::map<std::string, std::string> mydev;
		for (auto &e : h.rows) mydev[e.second.phys] = e.second.device;
		if (away) {   /* its weights come back now (timed: what bringing a model back costs on this device) */
			std::map<std::string, std::pair<uint64_t, uint64_t>> by;   /* per device: bytes from host memory or a file, from the spill directory */
			std::map<std::string, std::string> devname;
			for (auto &e : h.rows) if (!e.second.resident) {
				for (auto &i : e.second.ids) by[e.second.phys].first += i.second;
				devname[e.second.phys] = e.second.device;
			}
			for (auto &d : by) {   /* what the eviction wrote to the spill directory comes from there (only that: round 49 counted rounding as spilled) */
				auto sp = p->spilled.find(h.name + "|" + std::to_string(rank) + "|" + d.first);
				if (sp == p->spilled.end()) continue;
				uint64_t disk = std::min(sp->second, d.second.first);
				d.second.first -= disk; d.second.second += disk;
				p->spilled.erase(sp);
			}
			l.unlock();
			for (auto &d : by) {
				auto t0 = Clock::now();
				for (auto &pl : plans_on(rp.c, d.first)) if (has_reside(pl.first)) pl.first->b.plan_reside(pl.first->b.state, pl.second, SK_RESIDE_DEVICE, nullptr);
				double took = std::chrono::duration<double>(Clock::now() - t0).count();
				clear_error();
				std::lock_guard<std::mutex> l2(p->mu);
				uint64_t tot = d.second.first + d.second.second;
				if (took > 0 && d.second.first && !d.second.second) p->rate[d.first + "|host"] = (double)tot / took;
				if (took > 0 && d.second.second) { double hr = p->rate.count(d.first + "|host") ? p->rate[d.first + "|host"] : 0; double rest = took - (hr > 0 ? d.second.first / hr : 0); if (rest > 0) p->rate[d.first + "|spill"] = d.second.second / rest; }
				char rb[64];
				snprintf(rb, sizeof rb, "%.1f GB/s", took > 0 ? tot / took / 1e9 : 0.0);
				p->event("brought '" + myname + "' back to " + devname[d.first] + ": " + gb(tot) + " of weights in " + secs(took) + " (" + rb + (d.second.second ? ", " + gb(d.second.second) + " of it from the spill directory" : std::string()) + ")");
			}
			refresh(p);
		}
		if (!back.empty()) {
			if (l.owns_lock()) l.unlock();
			auto t0 = Clock::now();
			uint64_t n = 0;
			std::string dev;
			for (auto &b : back) { uint64_t k = 0; if (b.second.be->b.tensor_reside(b.second.be->b.state, b.first, SK_RESIDE_DEVICE, &k) == SK_OK) n += k; dev = mydev.count(b.second.phys) ? mydev[b.second.phys] : b.second.phys; }
			clear_error();
			double took = std::chrono::duration<double>(Clock::now() - t0).count();
			std::lock_guard<std::mutex> l2(p->mu);
			p->event("brought the state of '" + myname + "' back to " + dev + ": " + gb(n) + " in " + secs(took));
		}
		if (l.owns_lock()) l.unlock();
		std::lock_guard<std::mutex> l3(p->mu);
		auto hh = p->holders.find(g);
		if (hh != p->holders.end()) hh->second.started = Clock::now();
	};
	for (int round = 0;; round++) {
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
		std::shared_ptr<WakeToken> mytok = token && *token ? std::static_pointer_cast<WakeToken>(*token) : nullptr;
		auto me = std::find_if(p->waiting.begin(), p->waiting.end(), [&](const Waiter &w) { return mytok && w.tok == mytok; });
		Verdict v = evaluate(h, me, l);
		switch (v.k) {
		case Verdict::Evict: case Verdict::MoveState: {
			std::string nm = h.name;
			int rank = h.rank;
			l.unlock();
			if (v.k == Verdict::Evict) evict(p, v.cand, v.phys, v.device, nm, rank, v.over);
			else move_state(p, v.sm, v.phys, v.device, nm, rank, v.over);
			if (round > 64) return fail(SK_E_INTERNAL, "project: eviction did not settle");
			continue;
		}
		case Verdict::Wait: {
			auto now = Clock::now();
			if (me == p->waiting.end() && job && p->timeout > 0) {   /* it waits (its job is woken when something changes, or at its deadline) */
				Waiter w;
				auto tok = std::make_shared<WakeToken>();
				tok->job = job;
				*token = tok;
				w.tok = tok; w.g = g; w.rank = h.rank; w.seq = p->seq++; w.phys = T; w.since = now;
				w.deadline = now + std::chrono::microseconds((int64_t)(p->timeout * 1e6));
				w.why = v.why;
				p->waiting.push_back(w);
				p->waited++;
				timer_add(w.deadline, tok);
				if (v.hold_until != Clock::time_point{}) timer_add(v.hold_until, tok);
				*wait = true;
				return SK_OK;
			}
			if (me != p->waiting.end() && now < me->deadline) {
				me->why = v.why;
				if (v.hold_until != Clock::time_point{}) timer_add(v.hold_until, me->tok);   /* (looks again when the hold ends) */
				*wait = true;
				return SK_OK;
			}
			/* its time is up (or it may not wait): refused, with who holds the device */
			double waited = me != p->waiting.end() ? std::chrono::duration<double>(now - me->since).count() : 0;
			std::string devs;
			std::string detail = "{\"graph\":\"" + esc(h.name) + "\",\"waited\":" + std::to_string(waited) + ",\"for\":\"" + esc(v.why) + "\",\"held\":{";
			bool first = true;
			for (const std::string &d : D) {
				Held o = held_on(p, d, g);
				o.who.erase(std::remove_if(o.who.begin(), o.who.end(), [&](const Held::Who &w) { return w.name == h.name && w.rank == h.rank; }), o.who.end());   /* (its own model's other graphs: not who is in the way) */
				if (o.who.empty()) continue;
				std::string dn = d == "host" ? "host memory" : d;   /* (the device's name, not its physical id) */
				for (auto &e : mine) if (e.second.phys == d && d != "host") dn = e.second.device;
				devs += (devs.empty() ? std::string() : std::string(" ")) + "On " + dn + ": " + held_words(o) + ".";
				detail += (first ? "\"" : ",\"") + esc(d) + "\":" + held_json(o);
				first = false;
			}
			detail += "}}";
			p->refused++;
			std::string msg = "'" + h.name + "' (" + rank_name(h.rank) + ") " + (waited > 0 ? "waited " + secs(waited) + " for " : "could not get ") + v.why
				+ (p->timeout > 0 ? " (the project's lease timeout is " + secs(p->timeout) + ")." : " (the project does not let leases wait: lease timeout 0).") + (devs.empty() ? "" : " " + devs)
				+ " To run it sooner: give it a higher rank, give the project more memory there, or a longer lease timeout.";
			p->event("refused '" + h.name + "' after " + secs(waited) + " waiting for " + v.why);
			finish(l, it, fresh_holder, me, false);
			return fail_detail(SK_E_DOES_NOT_FIT, msg.c_str(), detail.c_str());
		}
		case Verdict::Refuse:
			p->refused++;
			p->event("refused '" + h.name + "': " + v.msg);
			finish(l, it, fresh_holder, me, true);   /* (a refused run holds nothing: what it brought is given back) */
			return fail_detail(SK_E_DOES_NOT_FIT, v.msg.c_str(), v.detail.c_str());
		case Verdict::Grant:
			after_grant(l, h, me);
			return SK_OK;
		}
	}
}

void lease_end(Lease &lease, const sk_graph *g)
{
	sk_project *p = lease.p;
	if (!p) return;
	{
		std::lock_guard<std::mutex> l(p->mu);
		auto it = p->holders.find(g);
		if (it != p->holders.end() && it->second.running > 0) {
			it->second.running--;
			it->second.ended = std::chrono::steady_clock::now();
			if (lease.turn) {   /* (a turn: the lease is the run) */
				auto &m = p->run_s[{ it->second.name, it->second.rank }];
				double sec = std::chrono::duration<double>(*it->second.ended - std::max(it->second.used, it->second.started)).count();   /* (the run, not bringing its weights back) */
				if (m.n >= 3) m.secs = m.n > 3 ? 0.8 * m.secs + 0.2 * sec : sec;   /* (the first runs of an arrangement left out: they bring weights in, warm caches) */
				m.n++;
			}
		}
		if (lease.turn) for (const std::string &d : lease.phys) if (p->busy[d] > 0) p->busy[d]--;
	}
	lease.p = nullptr;
	lease.phys.clear();
	if (p->scheduled() || p->budgets.load()) wake_all(p);
	sk_project_release(p);
}

void lease_unwait(sk_graph *g, std::shared_ptr<void> &token)
{
	if (!token) return;
	auto tok = std::static_pointer_cast<WakeToken>(token);
	{ std::lock_guard<std::mutex> l(tok->m); tok->job = nullptr; }
	sk_project *p = project_of(g);
	size_t n;
	{
		std::lock_guard<std::mutex> l(p->mu);
		n = p->waiting.size();
		p->waiting.erase(std::remove_if(p->waiting.begin(), p->waiting.end(), [&](const Waiter &w) { return w.tok == tok; }), p->waiting.end());
		n -= p->waiting.size();
	}
	token.reset();
	if (n) wake_all(p);   /* (it left the queue before its turn: one that waited behind it may go) */
}

void project_forget(sk_graph *g)
{
	if (g->project) {
		{
			std::lock_guard<std::mutex> l(g->project->mu);
			g->project->holders.erase(g);
			g->project->placed.erase(g);
			g->project->members.erase(g);
			std::set<const void *> live;   /* (state moved to host memory that no graph of the project binds any more: forgotten) */
			for (auto &h : g->project->holders) for (auto &x : h.second.st) live.insert(x.data);
			for (auto it = g->project->st_away.begin(); it != g->project->st_away.end();) if (live.count(it->first)) ++it; else it = g->project->st_away.erase(it);
			for (auto it = g->project->st_id.begin(); it != g->project->st_id.end();) if (live.count(it->first)) ++it; else it = g->project->st_id.erase(it);
		}
		wake_all(g->project);   /* (what it held is free) */
	}
	if (g->in_default) { sk_project *d = default_project(); std::lock_guard<std::mutex> l(d->mu); d->holders.erase(g); }
	if (!g->project) { sk_project *d = default_project(); std::lock_guard<std::mutex> l(d->mu); d->placed.erase(g); }
}

void project_placed(const sk_graph *g, const std::shared_ptr<Compiled> &c)
{
	sk_project *p = project_of(g);
	std::lock_guard<std::mutex> l(p->mu);
	p->placed[g] = c;
}


size_t residency_mark_giveback(sk_project *p)
{
	std::lock_guard<std::mutex> l(p->mu);
	return residency_mark_giveback_locked(p);
}

bool project_make_room(sk_graph *g)
{
	sk_project *p = project_of(g);
	/* (residency) the tensors made resident on a device come back first: a copy of what the owner holds on the host, cheaper than any model's weights. This may
	 * be libskein's compile thread: nothing is moved here, the owner is asked (sk_residency_giveback) and the run that failed is made again on its thread; this
	 * attempt is refused */
	if (residency_mark_giveback(p)) return false;
	if (!p->scheduled() && !p->budgets.load()) return false;
	refresh(p);
	Candidate best;
	std::string phys, device;
	bool found = false;
	{
		std::lock_guard<std::mutex> l(p->mu);
		std::set<std::string> ds;
		for (auto &e : p->holders) for (auto &r : e.second.rows) if (r.second.phys != "host") ds.insert(r.second.phys);
		for (const std::string &d : ds) {
			std::vector<Candidate> cs = candidates(p, d, g, Rows());
			if (cs.empty()) continue;
			if (!found || cs[0].rank < best.rank || (cs[0].rank == best.rank && cs[0].used < best.used)) {
				best = cs[0]; phys = d; found = true;
				for (auto &e : p->holders) for (auto &r : e.second.rows) if (r.second.phys == d) device = r.second.device;
			}
		}
	}
	if (!found) return false;
	evict(p, best, phys, device, graph_name(g), g->proj_rank, 0);
	return true;
}

/* step 8: the targets of a placed graph's option 'devices' (simulated ones from 'simulate'), with their physical device, memory and the cap given there */
static std::vector<sk_project::Target> placed_targets(const sk_graph *g)
{
	std::vector<sk_project::Target> ts;
	std::string dv, sim;
	for (const std::string &o : g->options) {
		if (o.compare(0, 8, "devices=") == 0) dv = o.substr(8);
		if (o.compare(0, 9, "simulate=") == 0) sim = o.substr(9);
	}
	skj *d = dv.empty() ? nullptr : skj_parse(dv.c_str()), *sd = sim.empty() ? nullptr : skj_parse(sim.c_str());
	if (d && (d->kind == SKJ_ARR || d->kind == SKJ_OBJ))
		for (const skj *z = d->child; z; z = z->next) {
			sk_project::Target t;
			bool listed = d->kind == SKJ_ARR || (z->key && *z->key && strspn(z->key, "0123456789") == strlen(z->key));
			if (listed && z->kind == SKJ_STR) t.name = z->str;
			else if (!listed) { t.name = z->key; t.cap = pl_parse_cap(z); }
			if (t.name.empty()) continue;
			if (const skj *x = sd ? skj_get(sd, t.name.c_str()) : nullptr) {   /* a simulated device */
				const skj *f;
				t.phys = (f = skj_get(x, "phys")) && f->kind == SKJ_STR ? f->str : "sim:" + t.name;
				t.total = (f = skj_get(x, "memory")) ? pl_parse_cap(f) : 0;
				t.host = !((f = skj_get(x, "kind")) && f->kind == SKJ_STR && strcmp(f->str, "cpu"));
			} else {
				std::string dev, phys;
				uint64_t total = 0;
				size_t c = t.name.find(':');
				BackendRec *be = c != std::string::npos ? backend_find(t.name.substr(0, c).c_str()) : nullptr;
				bool found = be && find_device(be, t.name.substr(c + 1), &dev, &phys, &total);
				for (size_t i = 0; i < backend_count() && !found; i++) { BackendRec *b = backend_at(i); if (b != &placer_rec) found = find_device(b, t.name, &dev, &phys, &total); }
				if (!found) continue;
				t.phys = phys; t.total = total; t.host = phys == "host";
			}
			ts.push_back(t);
		}
	skj_free(d); skj_free(sd);
	return ts;
}

static std::string secs_words(double s) { char b[32]; snprintf(b, sizeof b, s < 0.01 ? "%.1f ms" : s < 1 ? "%.0f ms" : "%.1f s", s < 1 ? s * 1e3 : s); return b; }

/* step 8, p->mu held: the placed models of p arranged on the fast devices (not the host). Order: how often they run (runs per round where
 * given, else its leases among the project's last 256 (ARR_WINDOW); a model keeps its place until another runs half as often again; then the higher rank, then the one
 * attached first). In that order each model gets what is left of a device's budget. One that does not fit costs something either way, and the
 * cheaper is chosen: on the slower devices (and what is left of the fast one), its runs take longer (the placement's estimate of a run either
 * way, its transfers included, scaled by the model's measured run time where it has run), times its runs per round; swapping, it gets the
 * fast device when it runs and the models in its way are moved off and back: its bytes and theirs over the measured restore rate (else the
 * device's link), times how often it follows another model there per round. */
static void arrange(sk_project *p)
{
	struct M { std::pair<std::string, int> k; uint64_t size = 0, moved = 0, seq = 0; double score = 0, runs = 0, swaps = 0; bool hinted = false, measured = false, ran_any = false; std::vector<sk_project::Target> ts; const sk_project::Member *mem = nullptr; std::shared_ptr<Prog> ran; uint64_t ran_est = 0, ran_seq = 0; };
	std::map<std::pair<std::string, int>, M> ms;
	uint64_t now = p->leases;
	bool any_hint = false;
	/* (round 99) SKEIN_ARRANGE_MEASURED=0: the arrangement decides by the placement's estimates alone, never by measured run times or
	 * restore rates (a test whose decision must not depend on the machine's load: a busy CPU measured 30 times its quiet run time) */
	const char *am = getenv("SKEIN_ARRANGE_MEASURED");
	bool use_measured = !(am && !strcmp(am, "0"));
	auto recent = [&](const std::deque<uint64_t> *q) { double n = 0; if (q) for (uint64_t t : *q) if (now - t < sk_project::ARR_WINDOW) n++; return n; };
	for (auto &e : p->members) {
		auto k = std::make_pair(e.second.name, e.second.rank);
		M &m = ms[k];
		if (m.ts.empty()) { m.k = k; m.seq = e.second.seq; m.ts = e.second.ts; }
		m.seq = std::min(m.seq, e.second.seq);
		if (e.second.prog && (!m.mem || e.second.est > m.mem->est || (e.second.est == m.mem->est && e.second.seq < m.mem->seq))) m.mem = &e.second;
		{   /* the program it last ran (specialised to its inputs' shapes: what the placement planned) in place of its bound's */
			auto h = p->holders.find(e.first);
			std::shared_ptr<Compiled> c = h != p->holders.end() ? h->second.c.lock() : nullptr;
			/* (members are kept by address, and the last of them in that order was taken: the arrangement estimated by whichever graph of the model the
			 * allocator put last, a Generator's prompt piece or its decode step, which differ in working memory by tens of MB. The largest estimate,
			 * the earliest made among equals) */
			if (c && c->be == &placer_rec && c->prog && (!m.ran || e.second.est > m.ran_est || (e.second.est == m.ran_est && e.second.seq < m.ran_seq))) { m.ran = c->prog; m.ran_est = e.second.est; m.ran_seq = e.second.seq; }
		}
		uint64_t size = e.second.est, moved = e.second.est;
		auto h = p->holders.find(e.first);   /* measured: what its plan holds over all its devices */
		if (h != p->holders.end() && !h->second.rows.empty()) {
			uint64_t w = 0, st = 0, wk = 0;
			for (auto &r : h->second.rows) { w += r.second.wbytes(); st += r.second.state; wk = std::max(wk, r.second.working); }
			size = w + st + wk;
			moved = w + st;   /* (what a swap moves: its weights and state; working memory is let go and taken again, not moved) */
		}
		m.size = std::max(m.size, size);
		m.moved = std::max(m.moved, moved);
		auto rq = p->run_times.find(k), sq = p->switch_times.find(k);
		m.runs = recent(rq == p->run_times.end() ? nullptr : &rq->second);
		m.swaps = recent(sq == p->switch_times.end() ? nullptr : &sq->second);
		auto ms_ = p->run_s.find(k);
		m.measured = ms_ != p->run_s.end() && ms_->second.n >= 8;   /* (also without SKEIN_ARRANGE_MEASURED: arranged again then, by the estimates) */
		m.ran_any = ms_ != p->run_s.end() && ms_->second.n > 0;
		if (p->hints.count(k.first)) { m.score = p->hints[k.first]; m.runs = m.score; m.swaps = 1; m.hinted = true; any_hint = true; }
		else m.score = m.runs;
	}
	if (any_hint) for (auto &m : ms) if (!m.second.hinted) { m.second.score = m.second.runs = 1; m.second.swaps = 1; }
	/* the order: the previous one kept unless a model runs half as often again as one before it */
	std::vector<M *> v;
	for (auto &m : ms) v.push_back(&m.second);
	auto prev = [&](const M *m) { auto it = std::find(p->arr_order.begin(), p->arr_order.end(), m->k); return it == p->arr_order.end() ? SIZE_MAX : (size_t)(it - p->arr_order.begin()); };
	auto before = [&](const M *a, const M *b) {
		if (a->score > 1.5 * b->score + 1e-9 && a->score > b->score) return true;
		if (b->score > 1.5 * a->score + 1e-9 && b->score > a->score) return false;
		size_t pa = prev(a), pb = prev(b);
		if (pa != pb && pa != SIZE_MAX && pb != SIZE_MAX) return pa < pb;
		if (a->score != b->score && (pa == SIZE_MAX || pb == SIZE_MAX)) return a->score > b->score;
		if (a->k.second != b->k.second) return a->k.second > b->k.second;
		return a->seq < b->seq;
	};
	for (size_t i = 1; i < v.size(); i++) for (size_t j = i; j > 0 && before(v[j], v[j - 1]); j--) std::swap(v[j], v[j - 1]);
	std::vector<std::pair<std::string, int>> order;
	for (M *m : v) order.push_back(m->k);
	sk_project::ArrKey key;
	for (auto &e : p->members) std::get<0>(key).emplace_back(e.second.name, e.second.rank, e.second.est);
	for (auto &d : p->devs) std::get<1>(key).emplace_back(d.phys, p->cap(d.phys));
	std::get<2>(key) = p->hints;
	for (M *m : v) std::get<3>(key).emplace_back(m->k, m->measured, m->ran ? m->ran_est + 1 : 0);
	if (key == p->arr_made) return;   /* (nothing changed: the caps stay, and the plans with them) */
	auto old = p->arr;
	p->arr_made = std::move(key);
	p->arr_order = order;
	p->arr.clear();
	/* the budget of the fast physical devices, and what is taken from it: commit() below is the only code that changes them */
	std::map<std::string, uint64_t> left, cap_of;   /* what is not given yet; the whole budget */
	std::map<std::string, uint64_t> work_max;   /* the largest working memory given there, on a backend whose plans share their working memory (ggml: one
	                                            * compute buffer per device, the largest plan's), so a model after it needs only what its own is more
	                                            * (round 54: every model's was added, and the SD VAE "did not fit" next to the UNet though their working
	                                            * memory is the same memory) */
	std::map<std::string, uint64_t> ws_paid;   /* the backend's own memory there (its workspace), paid once, by the first model given room on it (round
	                                           * 53: before, every model paid it; a model's placement takes it from its cap, so the caps of the models
	                                           * after the first are what is left and that) */
	std::map<std::string, std::vector<std::string>> holders_of;   /* who got it, for the reasons */
	std::map<std::string, std::string> label;
	for (M *m : v) for (auto &t : m->ts) {
		if (t.host || left.count(t.phys)) continue;
		uint64_t c = p->cap(t.phys);
		if (c == UINT64_MAX) c = t.total ? t.total : UINT64_MAX;   /* (cleanup 4: the device's memory; a run's plan takes what is free there now) */
		if (t.cap && t.cap < c) c = t.cap;
		left[t.phys] = cap_of[t.phys] = c;
		label[t.phys] = t.name.find(':') != std::string::npos ? t.name.substr(t.name.find(':') + 1) : t.name;
	}
	const char *per = any_hint ? "per round" : "per 256 runs of the project";
	auto caps_json = [&](const std::map<std::string, uint64_t> &c) { std::string s; for (auto &x : c) if (x.second) s += (s.empty() ? "{\"" : ",\"") + esc(x.first) + "\":" + std::to_string(x.second); return s.empty() ? s : s + "}"; };
	auto costed = [](const sk_project::Arr &a) { for (auto &x : a.slot) if (x.second.how == sk_project::Place::Swap || !x.second.decision.empty()) return true; return false; };
	auto shares_work = [&](const sk_project::Target &t) { BackendRec *be = backend_find(t.name.substr(0, t.name.find(':')).c_str()); return be && has_shared(be); };

	/* what model m gets of device t, with `need` of it left to place and `caps` given on the devices before: Fit (what is left of it fits next to the
	 * models before), Split (what is left of the budget), Swap (the whole budget when it runs; the eviction makes room) or None (1 byte). Changes
	 * nothing: commit() applies it */
	auto decide = [&](const M *m, const sk_project::Target &t, uint64_t need, const std::map<std::string, uint64_t> &caps, bool given, const std::string &slow) {
		sk_project::Slot s;
		s.need = need;
		if (need == 0) return s;
		const uint64_t l = left[t.phys], paid = ws_paid[t.phys], wmax = work_max[t.phys];
		uint64_t rest = 0;   /* (tp round 2) what its estimate puts on the fast devices not arranged yet: what is left to give after this one. A model
		                      * over three L4s was given "all of it (5.56 GB) on ggml-cuda:0", the part there, and the other two caps of 1 byte */
		uint64_t host_part = 0;   /* (compiler round 8) what its estimate puts in host memory with this budget */
		uint64_t ws_here = 0, work_here = 0;
		const bool shares = shares_work(t);
		auto credit = [&]() { return paid + (shares ? std::min(wmax, work_here) : 0); };   /* (what its cap gets beyond what is left: what it shares) */
		/* what its placement would put here given the whole budget, by its own estimate (the one it fits the caps with; what a model was
		 * measured to hold can be far less): nothing, and the device is left to the others */
		if (m->mem && m->mem->prog) {
			std::map<std::string, uint64_t> c = caps, planned, wsm, wkm;
			c[t.phys] = cap_of[t.phys] == UINT64_MAX ? 0 : cap_of[t.phys];
			/* (tp round 2) the fast devices not arranged yet at what is left of their budgets: left out, they were uncapped (a whole L4), the
			 * estimate put the rest of Llama-3.1-8B on the last of three, and the second was said not to be used */
			for (auto &x : m->ts) if (!x.host && !c.count(x.phys) && left.count(x.phys) && left[x.phys] != UINT64_MAX) c[x.phys] = std::max<uint64_t>(left[x.phys], 1);
			double ts_ = 0;
			const Prog &pg = m->ran ? *m->ran : *m->mem->prog;
			if (placement_estimate(pg, m->mem->scalars, m->mem->opts, caps_json(c), &ts_, nullptr, &planned, &wsm, &wkm) == SK_OK) {
				uint64_t b = planned.count(t.phys) ? planned[t.phys] : 0;
				ws_here = wsm.count(t.phys) ? wsm[t.phys] : 0;
				work_here = wkm.count(t.phys) ? wkm[t.phys] : 0;
				if (b == 0) {
					s.unused = true;
					s.reason = "none on " + label[t.phys] + ": its placement does not use it even with the whole budget (" + gb(cap_of[t.phys]) + "): by its estimate it needs more there, or runs as well elsewhere";
					return s;
				}
				need = b - std::min(b, (paid ? std::min(paid, ws_here) : 0) + (shares ? std::min(wmax, work_here) : 0));
				for (auto &x : m->ts) if (!x.host && x.phys != t.phys && !caps.count(x.phys) && planned.count(x.phys)) rest += planned[x.phys];
				std::set<std::string> hosts;
				for (auto &x : m->ts) if (x.host && planned.count(x.phys) && hosts.insert(x.phys).second) host_part += planned[x.phys];
			}
			clear_error();
		}
		s.need = need;
		s.ws = ws_here; s.work = work_here;
		if (l == UINT64_MAX || need <= l) {
			s.how = sk_project::Place::Fit;
			s.cap = l == UINT64_MAX ? 0 : l + credit();
			s.take = l == UINT64_MAX ? 0 : need;
			/* (compiler round 8) where its memory is: a model whose placement has part of it on the CPU within this budget was reported as
			 * "all of it (600 MB) on ggml-cuda:0" (the card's part; the 92 MB of a UNet's convolutions in host memory not said, nor the
			 * 474 MB of a language model whose table is looked up in host memory) */
			s.reason = (rest || host_part ? gb(need) + " of it on " : given ? "the rest (" + gb(need) + ") on " : std::string("all of it (") + gb(need) + ") on ") + label[t.phys];
			if (host_part) s.reason += ", " + gb(host_part) + " in host memory" + (slow.empty() ? std::string() : " (its placement runs that part on " + slow + " within this budget)");
			s.need = rest;
			return s;
		}
		/* it does not fit next to the models before it: the slower devices (and what is left here), or swapping, whichever costs less.
		 * A model already arranged and not measured yet keeps its place (the estimates alone do not move it) */
		auto o = old.find(m->k);
		auto os = o != old.end() ? o->second.slot.find(t.phys) : std::map<std::string, sk_project::Slot>::const_iterator();
		if (!m->hinted && !m->measured && o != old.end() && (costed(o->second) || m->ran_any) && os != o->second.slot.end()) {   /* (counted runs: once it has run, only its measured runs move it) */
			s = os->second;   /* (its how says it chose swapping: the note of what came of it is made from this) */
			if (s.cap >= cap_of[t.phys]) { s.take = l; s.need = 0; }   /* (swapped: the whole budget is its when it runs, nothing is arranged beside it) */
			else if (s.cap > 1) { s.take = std::min<uint64_t>(l, s.cap); s.need = need - std::min(need, s.take); }
			else { s.take = 0; s.need = need; }
			return s;
		}
		uint64_t share = l > need / 20 && l > (64ull << 20) ? l : 1;
		std::map<std::string, uint64_t> c_split = caps, c_full = caps;
		c_split[t.phys] = share > 1 ? share + credit() : share;
		c_full[t.phys] = cap_of[t.phys];
		double t_split = -1, t_full = -1;
		std::map<std::string, double> links;
		if (m->mem && m->mem->prog) {
			const Prog &pg = m->ran ? *m->ran : *m->mem->prog;
			if (placement_estimate(pg, m->mem->scalars, m->mem->opts, caps_json(c_split), &t_split, &links) != SK_OK) t_split = -1;
			if (placement_estimate(pg, m->mem->scalars, m->mem->opts, caps_json(c_full), &t_full, nullptr) != SK_OK) t_full = -1;
			/* measured: its runs under the arrangement in force give the time of that arrangement; the other is scaled by the estimates' ratio
			 * (a ratio holds better than the estimates themselves: a model's runs are of several sizes, a prompt's and a token's) */
			if (use_measured && m->measured && o != old.end() && t_split > 0 && t_full > 0) {
				double meas = p->run_s.find(m->k)->second.secs;
				auto oc = o->second.caps.find(t.phys);
				bool was_full = oc != o->second.caps.end() && oc->second >= cap_of[t.phys];
				if (was_full) { t_split = meas * t_split / t_full; t_full = meas; }
				else { t_full = meas * t_full / t_split; t_split = meas; }
			}
			clear_error();
		}
		auto rt = use_measured ? p->rate.find(t.phys + "|host") : p->rate.end();
		double rate = rt != p->rate.end() ? rt->second : links.count(t.phys) && links[t.phys] > 0 ? links[t.phys] : 3e9;
		bool rate_measured = rt != p->rate.end();
		/* what a swap moves: its weights and state, and those of the models before it that it pushes off (at most what they have) */
		uint64_t others = 0;
		for (auto &n : holders_of[t.phys]) for (M *x : v) if (x->k.first == n) others += x->moved;
		uint64_t displaced = std::min<uint64_t>(std::min<uint64_t>(need > l ? need - l : 0, cap_of[t.phys] - l), others);
		double cost_slow = t_split >= 0 && t_full >= 0 ? m->runs * std::max(0.0, t_split - t_full) : -1;
		double cost_swap = m->swaps * (double)(m->moved + displaced) / rate;
		const std::string other = slow.empty() ? "the other devices" : slow;
		auto costs = [&](const char *push) {   /* what each way costs, in words */
			char nb[1024];
			snprintf(nb, sizeof nb, "On %s: about %s more %s (%g run%s at %s instead of %s). Swapping: about %s %s (%g swap%s of %s: its weights and state, and those of the models it %s off, at %.3g GB/s%s)",
				other.c_str(), secs_words(cost_slow).c_str(), per, m->runs, m->runs == 1 ? "" : "s", secs_words(t_split).c_str(), secs_words(t_full).c_str(), secs_words(cost_swap).c_str(), per,
				m->swaps, m->swaps == 1 ? "" : "s", gb(m->moved + displaced).c_str(), push, rate / 1e9, rate_measured ? ", measured" : ", the device's link");
			return std::string(nb);
		};
		if (cost_slow >= 0 && cost_slow > cost_swap) {   /* swapping: the whole budget when it runs; the eviction makes room */
			s.reason = "by the estimates it does not fit next to the models before it on " + label[t.phys] + " (it needs up to " + gb(need) + " there, " + gb(l) + " is left). " + costs("pushes")
				+ ". Chose swapping: it gets " + label[t.phys] + " when it runs";
			s.how = sk_project::Place::Swap;
			s.cap = cap_of[t.phys];
			s.take = l;   /* (it gets the whole budget when it runs: the models after it are arranged beside nothing here. Before, they were given what the swap evicts them from: the batch got the card, and the interactive model was moved off it each turn) */
			s.need = 0;
			return s;
		}
		s.how = share > 1 ? sk_project::Place::Split : sk_project::Place::None;
		s.cap = share > 1 ? share + credit() : share;
		std::string who;
		for (auto &n : holders_of[t.phys]) who += (who.empty() ? "'" : ", '") + n + "'";
		if (share > 1) { s.reason = "up to " + gb(l) + " on " + label[t.phys] + " (what is left of its budget)"; s.take = l; s.need = need - l; }
		else s.reason = "none on " + label[t.phys] + (who.empty() ? std::string(" (no room)") : ": its budget holds " + who + ", which run" + (holders_of[t.phys].size() == 1 ? "s" : "") + " more often or rank higher");
		if (cost_slow >= 0) s.decision = ". " + costs("would push") + ". Chose " + other + ": nothing is moved between its turns";
		return s;
	};
	/* the only code that changes what is left of a budget, and who holds it */
	auto commit = [&](const M *m, const sk_project::Target &t, const sk_project::Slot &s) {
		uint64_t &l = left[t.phys];
		if (l != UINT64_MAX) l -= s.take;
		if (s.how != sk_project::Place::Fit && s.how != sk_project::Place::Split) return;
		if (!ws_paid[t.phys]) ws_paid[t.phys] = s.ws;
		if (shares_work(t) && s.work > work_max[t.phys]) work_max[t.phys] = s.work;
		holders_of[t.phys].push_back(m->k.first);
	};

	for (M *m : v) {
		sk_project::Arr a;
		a.score = m->score;
		std::string why, slow, decision;
		bool unused = false, given = false;   /* (unused: a fast device its placement would not use. given: a part of it given to a device before this one) */
		for (auto &t : m->ts) if (t.host) slow = t.name.find(':') != std::string::npos ? t.name.substr(t.name.find(':') + 1) : t.name;
		uint64_t need = std::max<uint64_t>(m->size, 1);   /* (a model of no weights measured or estimated yet still runs somewhere: round 60, a weightless graph got
		                                                    * caps of 1 byte, the "nothing left to place" of the devices after the one that took it all) */
		for (auto &t : m->ts) if (t.host) { uint64_t c = p->cap(t.phys); if (c != UINT64_MAX) a.caps[t.phys] = c; }
		for (auto &t : m->ts) {
			if (t.host) continue;
			sk_project::Slot s = decide(m, t, need, a.caps, given, slow);
			commit(m, t, s);
			a.caps[t.phys] = s.cap;
			need = s.need;
			given |= s.how == sk_project::Place::Fit;
			unused |= s.unused;
			if (!s.reason.empty()) why += (why.empty() ? "" : "; ") + s.reason;
			if (!s.decision.empty()) decision = s.decision;
			a.slot[t.phys] = std::move(s);
		}
		bool any_fast = false;
		std::string shared;
		for (auto &t : m->ts) { if (!t.host) any_fast = true; else shared += (shared.empty() ? "" : " and ") + (t.name.find(':') != std::string::npos ? t.name.substr(t.name.find(':') + 1) : t.name); }
		if (!any_fast) why = "all of it (" + gb(m->size) + ") in host memory, which " + shared + " share: nothing to arrange; its placement chooses where it runs";
		else if (need && !slow.empty()) why += "; the rest (" + gb(need) + ") on " + slow + (decision.empty() && !unused ? ", where it runs more slowly but nothing is moved between its turns" : "");
		a.why = why + decision;
		p->arr[m->k] = std::move(a);
	}
	for (auto &e : p->arr) { auto o = old.find(e.first); if (o == old.end() || o->second.caps != e.second.caps) p->run_s.erase(e.first); }   /* (a new arrangement: measured again) */
}

std::map<std::string, std::set<const void *>> project_resident(const sk_graph *g)
{
	std::map<std::string, std::set<const void *>> out;
	if (!g) return out;
	sk_project *p = project_of(g);
	struct Todo { std::shared_ptr<Compiled> c; std::vector<StateRef> st; std::vector<const void *> params; };
	std::vector<Todo> todo;
	{
		std::lock_guard<std::mutex> l(p->mu);
		for (auto &h : p->holders) if (h.first != g) if (auto c = h.second.c.lock()) if (c->be != &placer_rec || !same_placement(c->plan)) todo.push_back({ c, h.second.st, h.second.params });
		for (auto &h : p->placed) if (h.first != g && !p->holders.count(h.first)) if (auto c = h.second.lock()) if (c->be != &placer_rec || !same_placement(c->plan)) todo.push_back({ c, {}, {} });   /* (its captured tensors not known here: a placed plan's stages name theirs) */
	}
	{   /* g's own plans of other programs (another shape of the same graph: a model's prefill and its decode step); not those of the program being
		 * placed (same_placement(): its own stages are freed before the new ones are made) */
		sk_graph *gg = const_cast<sk_graph *>(g);
		std::unique_lock<std::recursive_mutex> gl(gg->mu, std::defer_lock);
		if (!tl_report && gl.try_lock()) {
			std::map<std::shared_ptr<Compiled>, Bound *> mine;   /* (each with its bound: the captured tensors of g that the plan reads) */
			std::function<void(Bound *)> walk = [&](Bound *b) {
				if (b->compiled) mine.emplace(b->compiled, b);
				for (auto &e : b->spec) if (e.second) mine.emplace(e.second, b);
				for (auto &e : b->expanded) if (e.second) walk(e.second.get());
			};
			for (auto &e : gg->cache) if (e.second) walk(e.second.get());
			for (auto &c : mine) if (c.first->be != &placer_rec || !same_placement(c.first->plan)) todo.push_back({ c.first, {}, c.second->prog ? param_data(c.second->prog->params) : std::vector<const void *>() });
		}
	}
	/* (the rows as refresh() makes them, without the project's lock; a placed plan another thread is placing now is left out: try_only) */
	for (auto &t : todo)
		for (auto &e : rows_of(t.c, t.st, t.params, true))
			if (e.second.resident) out[e.first].insert(e.second.params.begin(), e.second.params.end());
	return out;
}

std::string project_cache(const sk_graph *g)
{
	if (!g->project) return "";
	std::lock_guard<std::mutex> l(g->project->mu);
	return g->project->cache_dir;
}

std::string project_caps(const sk_graph *g)
{
	sk_project *p = project_of(g);
	if (p->scheduled()) {   /* step 8: arranged with the project's other placed graphs */
		std::vector<sk_project::Target> ts = placed_targets(g);
		uint64_t est = 0;
		std::shared_ptr<Prog> prog;
		std::vector<sk_scalar> scalars;
		{   /* its program: the bound with the most captured bytes (the cost model plans it with other caps) */
			sk_graph *gg = const_cast<sk_graph *>(g);
			std::lock_guard<std::recursive_mutex> gl(gg->mu);
			for (auto &e : gg->cache) {
				if (!e.second || !e.second->prog) continue;
				Bound *fb = folded_of(e.second.get());   /* (ternary round 5: as it runs, with the weights folded from others) */
				uint64_t m = 0;
				for (const DLManagedTensorVersioned *t : fb->prog->params) {
					if (!t) continue;
					uint64_t k = 1;
					for (int i = 0; i < t->dl_tensor.ndim; i++) k *= (uint64_t)t->dl_tensor.shape[i];
					m += (k * t->dl_tensor.dtype.bits * std::max<uint16_t>(t->dl_tensor.dtype.lanes, 1) + 7) / 8;
				}
				if (!prog || m > est) { est = m; prog = fb->prog; scalars = fb->scalars; }
			}
		}
		/* (widen round 7) its options with the policy its plans are made under (the project's settings, the graph's own, its config: as
		 * graph_options(), without the budgets, which are this): the estimate applies that policy (placement_estimate) */
		std::vector<std::string> opts = project_policy(g);
		opts.insert(opts.end(), g->options.begin(), g->options.end());
		{
			std::lock_guard<std::mutex> cl(g->config->mu);
			opts.insert(opts.end(), g->config->kv.begin(), g->config->kv.end());
		}
		std::lock_guard<std::mutex> l(p->mu);
		auto it = p->members.find(g);
		if (it == p->members.end()) {
			sk_project::Member m;
			m.name = graph_name(g); m.rank = g->proj_rank; m.ts = ts; m.seq = p->member_seq++; m.est = est;
			it = p->members.emplace(g, m).first;
		} else if (est > it->second.est) it->second.est = est;
		if (prog && (!it->second.prog || est >= it->second.est)) { it->second.prog = prog; it->second.scalars = scalars; it->second.opts = opts;
			/* (round 99) the project's own cache with it: the arrangement's estimates read the device profile its placements read (they read
			 * the default one: a project's profile left out of the choice) */
			if (!p->cache_dir.empty()) it->second.opts.push_back("project_cache=\"" + p->cache_dir + "\""); }
		arrange(p);
		auto a = p->arr.find({ it->second.name, it->second.rank });
		if (a != p->arr.end() && p->arr.size() > 1) {   /* (one model alone: nothing to arrange; its placement has the devices and the budgets, as in
		                                                 * the default project. Round 60: every graph of a project of its own was capped by the
		                                                 * arrangement, and a model that fits the first device was kept off the others) */
			std::string s;
			for (auto &c : a->second.caps) if (c.second) s += (s.empty() ? "{\"" : ",\"") + esc(c.first) + "\":" + std::to_string(c.second);
			if (!s.empty()) return s + "}";
		}
		if (!p->budgets.load()) return "";
	}
	if (!p->budgets.load()) return "";
	std::lock_guard<std::mutex> l(p->mu);
	std::string s;
	std::set<std::string> seen;
	for (auto &d : p->devs) {
		uint64_t c = p->cap(d.phys);
		if (c == UINT64_MAX || !seen.insert(d.phys).second) continue;
		s += (s.empty() ? "{\"" : ",\"") + esc(d.phys) + "\":" + std::to_string(c);
	}
	return s.empty() ? s : s + "}";
}

/* (tp round 1) sk_host_api.device_memory_left: what a plan compiled now for the graph prepared on this thread may still allocate on a device under
 * its project's budget there (the budget of the physical device less what the project's graphs hold on it, this graph's other plans included).
 * The budget was checked only when a run took its lease, after the compile: ggml had allocated a plan's weights by then, and a model that did
 * not fit its budget took the device's memory past it until it was refused (lw1, a GPU shared with a production service: 28.6 GB asked for
 * under a 6 GB budget). No graph, no project budget, a device the project does not list: UINT64_MAX */
/* (residency) the bytes of tensors made resident on a physical device that no live graph's state row names (those a row names are in h.state already) */
static uint64_t promoted_uncounted(sk_project *p, const std::string &phys, const Held &h)
{
	auto it = p->promoted.find(phys);
	if (it == p->promoted.end()) return 0;
	std::vector<std::pair<const void *, uint64_t>> charges;
	{
		std::lock_guard<std::mutex> ll(it->second->mu);
		for (auto &w : it->second->v) if (auto c = w.lock()) if (c->alive) charges.push_back({ c->key, c->bytes });
	}
	uint64_t n = 0;
	for (const auto &c : charges) if (!h.st.count(c.first)) n += c.second;
	return n;
}

extern thread_local const sk_graph *tl_compiling;
uint64_t device_memory_left_api(const char *backend, const char *device)
{
	const sk_graph *g = tl_compiling;
	if (!g || !backend || !device) return UINT64_MAX;
	sk_project *p = project_of(g);
	if (!p->budgets.load()) return UINT64_MAX;
	std::string target = std::string(backend) + ":" + device, phys;
	{
		std::lock_guard<std::mutex> l(p->mu);
		for (const auto &d : p->devs) if (d.target == target) { phys = d.phys; break; }
		if (phys.empty() || p->cap(phys) == UINT64_MAX) return UINT64_MAX;
	}
	refresh(p);
	std::lock_guard<std::mutex> l(p->mu);
	uint64_t cap = p->cap(phys);
	Held h = held_on(p, phys, nullptr);
	uint64_t held = h.weights + h.state + promoted_uncounted(p, phys, h);   /* (memory limits are guidance: what stays; the working memory of the graphs is temporary; the promoted tensors of graphs that are gone stay too) */
	return held >= cap ? 0 : cap - held;
}

/* (residency) what a host tensor made resident on `target` ("backend:device") may take: the device's budget under the graph's project less what the project holds
 * there, the promoted tensors included (UINT64_MAX: no budget). *ctr: the project's count of them on that device, to be charged */
uint64_t project_promote_room(const sk_graph *g, const std::string &target, std::shared_ptr<ResCharges> *list)
{
	sk_project *p = project_of(g);
	std::string phys;
	{
		std::lock_guard<std::mutex> l(p->mu);
		for (const auto &d : p->devs) if (d.target == target) { phys = d.phys; break; }
		if (phys.empty()) return UINT64_MAX;
		auto &c = p->promoted[phys];
		if (!c) { c = std::make_shared<ResCharges>(); residency_register_list(c); }
		*list = c;
		if (!p->budgets.load() || p->cap(phys) == UINT64_MAX) return UINT64_MAX;
	}
	refresh(p);
	std::lock_guard<std::mutex> l(p->mu);
	const uint64_t cap = p->cap(phys);
	Held h = held_on(p, phys, nullptr);
	std::vector<std::pair<const void *, uint64_t>> charges;
	{   /* the promoted tensors alive */
		std::lock_guard<std::mutex> ll((*list)->mu);
		auto &v = (*list)->v;
		for (size_t i = 0; i < v.size();) {
			auto c = v[i].lock();
			if (!c || !c->alive) { v.erase(v.begin() + (long)i); continue; }
			charges.push_back({ c->key, c->bytes });
			i++;
		}
	}
	const uint64_t room = residency_room(cap, h.weights, h.state, h.st, charges);
	if (getenv("SKEIN_PLACE_DEBUG")) fprintf(stderr, "residency: room on %s: cap %" PRIu64 ", weights %" PRIu64 ", state %" PRIu64 ", %zu promoted: room %" PRIu64 "\n", target.c_str(), cap, h.weights, h.state, charges.size(), room);
	return room;
}

/* what a tensor made resident may take of a device under its budget: the cap less the weights and state the project's graphs hold there and the promoted
 * tensors that no live graph's state row names (a row counts the ones it names in `state` already, by the tensor's device address) */
uint64_t residency_room(uint64_t cap, uint64_t weights, uint64_t state, const std::map<const void *, uint64_t> &rows, const std::vector<std::pair<const void *, uint64_t>> &charges)
{
	uint64_t promoted = 0;
	for (const auto &c : charges) if (!rows.count(c.first)) promoted += c.second;
	const uint64_t held = weights + state + promoted;
	return held >= cap ? 0 : cap - held;
}

sk_status project_compile_failed(sk_graph *g, sk_status st)
{
	sk_project *p = project_of(g);
	if (st != SK_E_OUT_OF_MEMORY) return st;
	std::string why = last_error()->message;
	if (!(g->project || p->budgets.load())) return fail(SK_E_DOES_NOT_FIT, "The program does not fit the device as it is now: %s", why.c_str());   /* (memory round) no project to say what else holds the memory: still a refusal, not a run-time error */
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

static sk_status refuse_default(const char *what);

SK_API sk_status sk_project_create(sk_project **out)
{
	if (!out) return fail(SK_E_INVALID_ARGUMENT, "sk_project_create(): NULL argument");
	*out = new sk_project;
	return SK_OK;
}

SK_API void sk_default_device_off(const char *reason) { default_device_off(reason); }

void sk::default_project_event(const std::string &text)
{
	sk_project *p = default_project();
	std::lock_guard<std::mutex> l(p->mu);
	p->event(text);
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
	if (p->is_default) return refuse_default("sk_project_set_device()");
	if (fraction < 0 || fraction > 1 || std::isnan(fraction)) return fail(SK_E_VALUE, "A budget fraction is between 0 and 1 (it is %g for '%s')", fraction, target);
	if (role != SK_ROLE_COMPUTE && role != SK_ROLE_OVERFLOW) return fail(SK_E_VALUE, "Unknown device role %d", role);
	std::string t = target, dev, phys, full;
	uint64_t total = 0;
	bool found = false;
	size_t colon = t.find(':');
	BackendRec *named = colon != std::string::npos ? backend_find(t.substr(0, colon).c_str()) : nullptr;
	if (t == "cpu" || t == "host") { found = true; full = "cpu"; phys = "host"; total = host_memory_total(); }   /* (host memory, whichever backend uses it) */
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
	p->gen = next_project_gen();
	d->target = full; d->phys = phys; d->total = total;
	d->budget = budget; d->fraction = fraction; d->reserve = reserve; d->role = role;
	bool any = false;
	for (auto &x : p->devs) if (x.budget || x.fraction > 0 || x.reserve) any = true;
	p->budgets = any;
	return SK_OK;
}

/* ---- round 60: a project's settings, its devices in one string, its recipes ----
 *
 * Where a setting comes from, in order (docs/design/project.md, "Settings"): an operation's own (a MatMul's precision) > the recipe's in the
 * project (sk_project_add) > the project's (sk_project_set_setting) > what `prefer` implies. The default project has every device found and
 * default settings; nothing changes it. */

namespace {

const char *const SETTING_KEYS[] = { "prefer", "matmul_precision", "deterministic", "fused_kernels", "require_kernels", "numerics", "batching", "max_batch",
	"max_batch_tokens", "backend", "placement", "plan", "replan" };

bool is_policy_setting(const std::string &k)
{
	return k == "prefer" || k == "matmul_precision" || k == "deterministic" || k == "fused_kernels" || k == "require_kernels" || k == "numerics" || k == "batching" || k == "max_batch" || k == "max_batch_tokens"
		|| k == "plan" || k == "replan";
}

/* A project's option no backend reads is an error (as PyTorch's unexpected keyword): a misspelled key, or one a backend has dropped, would
 * otherwise run the plan under another setting than the one asked for. Accepted: the policy's settings, libskein's own options, and the keys the
 * backend names (sk_backend.option_keys; all declaring backends' when none is named; a named backend that declares none is not checked) */
std::string unknown_option(const std::map<std::string, std::string> &om, const std::string &be)
{
	static const char *const core_keys[] = { "device", "devices", "placement", "simulate", "async_min_ns", "profile", "lower", "lookup_tables", "tp_collectives",
		"tp_test_delay_ms", "tp_test_delay_rank", "tp_test_fail_rank", "tp_test_late_rank", "tp_timeout_ms", "pins", "workload", "dimensions", "stage_options", "keep_apart", "project_caps", "project_cache" };
	std::set<std::string> ok;
	for (const char *k : core_keys) ok.insert(k);
	for (const char *k : SETTING_KEYS) ok.insert(k);
	for (size_t i = 0; i < backend_count(); i++) {
		BackendRec *r = backend_at(i);
		if (!be.empty() && r->name != be) continue;
		const bool named = r->b.struct_size >= offsetof(sk_backend, option_keys) + sizeof r->b.option_keys && r->b.option_keys;
		if (named) { for (const char *const *k = r->b.option_keys; *k; k++) ok.insert(*k); }
		else if (r->name != "reference" && !be.empty()) return "";   /* (the backend named, and it names none: any key may be its own; when it is chosen by the project's devices, only the others' count) */
	}
	for (auto &e : om) {
		if (ok.count(e.first) || !e.first.compare(0, 2, "__")) continue;
		std::string all;
		for (auto &k : ok) all += (all.empty() ? "" : ", ") + k;
		return "Project: no option '" + e.first + "' for " + (be.empty() ? std::string("any backend") : "the backend '" + be + "'") + " (accepted: " + all + ")";
	}
	return "";
}

std::string trim(const std::string &s)
{
	size_t a = s.find_first_not_of(" \t\n\r"), b = s.find_last_not_of(" \t\n\r");
	return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
}

bool parse_flag(const std::string &v, bool &out)
{
	if (v == "true" || v == "1" || v == "yes" || v == "on") { out = true; return true; }
	if (v == "false" || v == "0" || v == "no" || v == "off") { out = false; return true; }
	return false;
}

/* "20G", "512M", "1.5T", "123456" (bytes) */
bool parse_size(const std::string &v, uint64_t &out)
{
	const char *s = v.c_str();
	char *end = nullptr;
	double x = strtod(s, &end), m = 1;
	if (end == s || !(x >= 0)) return false;
	switch (*end) {
	case 0: break;
	case 'k': case 'K': m = 1024.0; end++; break;
	case 'm': case 'M': m = 1048576.0; end++; break;
	case 'g': case 'G': m = 1073741824.0; end++; break;
	case 't': case 'T': m = 1099511627776.0; end++; break;
	default: return false;
	}
	if (*end == 'B' || *end == 'b') end++;
	if (*end || !(x * m < 9.2e18)) return false;
	out = (uint64_t)(x * m);
	return true;
}

std::string size_words(uint64_t b)
{
	char t[40];
	if (b && b % 1073741824ull == 0) snprintf(t, sizeof t, "%" PRIu64 "G", (uint64_t)(b / 1073741824ull));
	else if (b && b % 1048576ull == 0) snprintf(t, sizeof t, "%" PRIu64 "M", (uint64_t)(b / 1048576ull));
	else snprintf(t, sizeof t, "%" PRIu64, b);
	return t;
}

/* a setting's value checked and in its usual form (*canon); false: *why says what is wrong with it */
bool check_setting(const std::string &k, const std::string &v, std::string &canon, std::string &why)
{
	bool f;
	canon = v;
	auto one_of = [&](std::initializer_list<const char *> ok, const char *what) {
		for (const char *o : ok) if (v == o) return true;
		why = std::string(what) + " is ";
		size_t i = 0;
		for (const char *o : ok) { why += (i ? (i + 1 == ok.size() ? " or '" : ", '") : "'") + std::string(o) + "'"; i++; }
		why += ", not '" + v + "'";
		return false;
	};
	if (k == "prefer") return one_of({ "speed", "balance", "accuracy" }, "prefer");
	if (k == "matmul_precision") return one_of({ "medium", "high", "highest" }, "the matmul precision");
	if (k == "numerics") return one_of({ "exact", "llama.cpp", "mixed", "auto" }, "numerics");
	if (k == "batching") return one_of({ "dynamic", "off" }, "batching");
	if (k == "placement") return one_of({ "auto", "pipeline", "single", "replicate", "tensor" }, "the placement");
	if (k == "plan") {   /* (round 99) a recorded plan (sk_graph_plan_json), replayed when deterministic */
		skj *d = skj_parse(v.c_str());
		bool ok = d && d->kind == SKJ_OBJ && skj_get(d, "plans") && skj_get(d, "fingerprint");
		skj_free(d);
		if (!ok) { why = "plan is a recorded plan (Project::plan(): JSON with \"fingerprint\" and \"plans\")"; return false; }
		return true;
	}
	if (k == "deterministic" || k == "fused_kernels" || k == "require_kernels" || k == "replan") {
		if (!parse_flag(v, f)) { why = k + " is true or false (1, 0, yes, no, on, off), not '" + v + "'"; return false; }
		canon = f ? "true" : "false";
		return true;
	}
	if (k == "max_batch" || k == "max_batch_tokens") {
		char *end = nullptr;
		if (k == "max_batch" && v == "auto") { canon = "auto"; return true; }   /* (round 103: measured per stage, the default) */
		long long n = strtoll(v.c_str(), &end, 10);
		if (v.empty() || *end || n < 0) { why = k + " is a whole number of " + (k == "max_batch" ? "rows" : "tokens") + ", 0 or more (" + (k == "max_batch" ? "0 or 'auto': measured per stage" : "0: no cap") + "), not '" + v + "'"; return false; }
		canon = std::to_string(n);
		return true;
	}
	if (k == "backend") {
		if (v == "auto" || backend_find(v.c_str())) return true;
		why = "no backend '" + v + "' (";
		for (size_t i = 0; i < backend_count(); i++) { if (backend_at(i) == &placer_rec) continue; why += backend_at(i)->name + ", "; }
		why += "auto)";
		return false;
	}
	why = "no setting '" + k + "' (prefer, matmul_precision, deterministic, fused_kernels, require_kernels, numerics, batching, max_batch, max_batch_tokens, backend, placement, plan, replan, option.<a backend option>)";
	return false;
}

bool is_setting(const std::string &k) { for (const char *x : SETTING_KEYS) if (k == x) return true; return !k.compare(0, 7, "option.") && k.size() > 7; }

struct DevEntry { std::string text, target; uint64_t budget = 0, reserve = 0; double fraction = 0; int role = SK_ROLE_COMPUTE; };

/* the devices string: entries separated by commas, each target[=budget][:role] (docs/design/project.md, "The devices string") */
bool parse_devices(const std::string &s, std::vector<DevEntry> &out, std::string &why)
{
	size_t a = 0;
	if (trim(s).empty()) return true;   /* (none named: every device found) */
	for (;;) {
		size_t c = s.find(',', a);
		DevEntry e;
		e.text = trim(s.substr(a, c == std::string::npos ? std::string::npos : c - a));
		std::string t = e.text;
		if (t.empty()) { why = "an empty entry (entries are separated by single commas)"; return false; }
		for (const char *r : { ":overflow", ":compute" }) {
			size_t n = strlen(r);
			if (t.size() > n && !t.compare(t.size() - n, n, r)) { e.role = !strcmp(r, ":overflow") ? SK_ROLE_OVERFLOW : SK_ROLE_COMPUTE; t = trim(t.substr(0, t.size() - n)); break; }
		}
		size_t eq = t.find('=');
		e.target = trim(t.substr(0, eq));
		if (e.target.empty()) { why = "'" + e.text + "' names no device"; return false; }
		if (eq != std::string::npos) {
			std::string amt = trim(t.substr(eq + 1));
			bool ok;
			if (!amt.empty() && amt.back() == '%') {
				char *end = nullptr;
				double pc = strtod(amt.c_str(), &end);
				ok = end == amt.c_str() + amt.size() - 1 && pc > 0 && pc <= 100;
				e.fraction = pc / 100;
			} else if (!amt.empty() && amt[0] == '-') ok = parse_size(amt.substr(1), e.reserve) && e.reserve > 0;
			else ok = parse_size(amt, e.budget) && e.budget > 0;
			if (!ok) { why = "'" + e.text + "': '" + amt + "' is not a budget (a size such as 20G, a share such as 90%, or -2G: all but 2G)"; return false; }
		}
		out.push_back(e);
		if (c == std::string::npos) break;
		a = c + 1;
	}
	return true;
}

/* "rpc://host:port": the device of that ggml-rpc server, by its physical id (the ggml plugin's) */
std::string rpc_device(const std::string &target)
{
	for (size_t i = 0; i < backend_count(); i++) {
		BackendRec *be = backend_at(i);
		const sk_backend_device *ds = nullptr;
		size_t n = 0;
		if (be == &placer_rec || !be->b.devices || backend_devices(be, &ds, &n) != SK_OK) { clear_error(); continue; }
		for (size_t k = 0; k < n; k++)
			if (ds[k].physical_id && !strncmp(ds[k].physical_id, target.c_str(), target.size()) && (!ds[k].physical_id[target.size()] || ds[k].physical_id[target.size()] == '#'))
				return be->name + ":" + ds[k].name;
	}
	return "";
}

} // namespace

static sk_status set_setting(sk_project *p, const std::string &k, const std::string &v, const std::string &source)
{
	std::string canon = v, why;
	if (!is_setting(k)) { check_setting(k, v, canon, why); return fail(SK_E_VALUE, "%s: %s", source.c_str(), why.c_str()); }
	if (!v.empty() && k.compare(0, 7, "option.") && !check_setting(k, v, canon, why)) return fail(SK_E_VALUE, "%s: %s", source.c_str(), why.c_str());
	std::lock_guard<std::mutex> l(p->set_mu);
	if (canon.empty()) p->settings.erase(k); else p->settings[k] = { canon, source };
	p->gen = next_project_gen();
	p->policy.clear();
	for (auto &e : p->settings) if (is_policy_setting(e.first)) p->policy.push_back(e.first + "=" + e.second.value);
	sk::settings_gen++;
	return SK_OK;
}

static sk_status set_devices(sk_project *p, const std::string &spec, const std::string &source)
{
	std::vector<DevEntry> es;
	std::string why;
	if (!parse_devices(spec, es, why)) return fail(SK_E_VALUE, "%s: %s", source.c_str(), why.c_str());
	std::vector<sk_project::Dev> was;
	{ std::lock_guard<std::mutex> l(p->mu); was.swap(p->devs); }
	for (DevEntry &e : es) {
		std::string t = e.target;
		if (!t.compare(0, 6, "rpc://")) {
			t = rpc_device(e.target);
			if (t.empty()) { std::lock_guard<std::mutex> l(p->mu); p->devs.swap(was); return fail(SK_E_VALUE, "%s: '%s': no ggml-rpc server's device at %s (is the server running, and was ggml built with GGML_RPC?)", source.c_str(), e.text.c_str(), e.target.c_str() + 6); }
		}
		if (sk_project_set_device(p, t.c_str(), e.budget, e.fraction, e.reserve, e.role) != SK_OK) {
			std::string m = last_error()->message;
			std::lock_guard<std::mutex> l(p->mu);
			p->devs.swap(was);
			return fail(SK_E_VALUE, "%s: '%s': %s", source.c_str(), e.text.c_str(), m.c_str());
		}
	}
	std::lock_guard<std::mutex> l(p->set_mu);
	p->devices_source = source;
	return SK_OK;
}

static sk_status open_into(sk_project *p, const std::string &dir, const std::string &source);

/* the policy settings of the project a graph runs in, as "key=value" (graph_options() puts them first: the graph's own win) */
std::vector<std::string> sk::project_policy(const sk_graph *g)
{
	sk_project *p = project_of(g);
	std::lock_guard<std::mutex> l(p->set_mu);
	return p->policy;
}

static sk_status refuse_default(const char *what)
{
	return fail(SK_E_STATE, "%s: the default project does not change (every device found, default settings); make a project of your own for other devices or settings", what);
}

SK_API sk_status sk_project_set_setting(sk_project *p, const char *key, const char *value, const char *source)
{
	if (!p || !key) return fail(SK_E_INVALID_ARGUMENT, "sk_project_set_setting(): NULL argument");
	if (p->is_default) return refuse_default("sk_project_set_setting()");
	return set_setting(p, key, value ? value : "", source && *source ? source : key);
}

SK_API sk_status sk_project_set_devices(sk_project *p, const char *devices, const char *source)
{
	if (!p || !devices) return fail(SK_E_INVALID_ARGUMENT, "sk_project_set_devices(): NULL argument");
	if (p->is_default) return refuse_default("sk_project_set_devices()");
	return set_devices(p, devices, source && *source ? source : "devices");
}

/* the devices as the devices string */
static std::string devices_string(const sk_project *p)
{
	std::string s;
	for (const sk_project::Dev &d : p->devs) {
		if (!s.empty()) s += ", ";
		s += d.target;
		if (d.budget) s += "=" + size_words(d.budget);
		else if (d.fraction > 0) { char t[32]; snprintf(t, sizeof t, "=%g%%", d.fraction * 100); s += t; }
		else if (d.reserve) s += "=-" + size_words(d.reserve);
		if (d.role == SK_ROLE_OVERFLOW) s += ":overflow";
	}
	return s;
}

SK_API sk_status sk_project_settings(sk_project *p, const sk_graph *recipe, char **json_out)
{
	if (!json_out) return fail(SK_E_INVALID_ARGUMENT, "sk_project_settings(): NULL argument");
	if (!p) p = default_project();
	std::map<std::string, sk_project::Setting> rs;   /* the recipe's: its own, then what the rest resolve to for it */
	if (recipe) {
		sk_graph *rt = nullptr;
		sk_status st = sk_project_graph(p, recipe, &rt);
		if (st != SK_OK) return st;
		char *cj = nullptr;
		st = sk_graph_config_json(rt, &cj);
		sk_graph_release(rt);
		if (st != SK_OK) return st;
		{
			std::lock_guard<std::mutex> l(p->mu);
			auto it = p->recipes.find(recipe);
			if (it != p->recipes.end()) for (auto &e : it->second.kv) rs[e.first] = { e.second, it->second.src[e.first] };
		}
		std::lock_guard<std::mutex> l(p->set_mu);
		if (skj *doc = skj_parse(cj)) {
			for (const skj *e = doc->child; e; e = e->next) {
				if (!e->key || !is_policy_setting(e->key) || rs.count(e->key) || p->settings.count(e->key) || e->kind == SKJ_NULL) continue;
				std::string v = e->kind == SKJ_STR ? e->str : e->kind == SKJ_NUM ? std::to_string((long long)e->num) : skj_true(e) ? "true" : "false";
				rs[e->key] = { v, "what prefer implies" };
			}
			skj_free(doc);
		}
		sk_free_string(cj);
	}
	std::string devs, targets;
	{
		std::lock_guard<std::mutex> l(p->mu);
		devs = devices_string(p);
		for (const sk_project::Dev &d : p->devs) if (d.role == SK_ROLE_COMPUTE && d.target != "cpu") targets += std::string(targets.empty() ? "\"" : ", \"") + esc(d.target) + "\"";
	}
	std::lock_guard<std::mutex> l(p->set_mu);
	std::string s = "{\"devices\": {\"value\": \"" + esc(devs) + "\", \"source\": \"" + esc(devs.empty() ? std::string("every device found") : p->devices_source.empty() ? std::string("set by the program") : p->devices_source)
		+ "\", \"targets\": [" + targets + "]}";
	std::map<std::string, sk_project::Setting> all = p->settings;
	for (auto &e : rs) all[e.first] = e.second;
	auto typed = [](const std::string &k, const std::string &v) -> std::string {   /* (values as JSON of their type: booleans, counts, a backend option's JSON) */
		if (v == "true" || v == "false") return v;
		if (!v.empty() && v.find_first_not_of("0123456789") == std::string::npos && v.size() < 19) return v;
		if (!k.compare(0, 7, "option.")) { if (skj *j = skj_parse(v.c_str())) { skj_free(j); return v; } }
		return "\"" + esc(v) + "\"";
	};
	for (auto &e : all) s += ", \"" + esc(e.first) + "\": {\"value\": " + typed(e.first, e.second.value) + ", \"source\": \"" + esc(e.second.source) + "\"}";
	*json_out = strdup((s + "}").c_str());
	return *json_out ? SK_OK : fail(SK_E_OUT_OF_MEMORY, "sk_project_settings(): out of memory");
}

/* a setting's value as explain() shows it: a recorded plan by its fingerprint */
static std::string shown(const std::string &k, const std::string &v)
{
	if (k != "plan") return v;
	skj *d = skj_parse(v.c_str());
	const skj *f = d ? skj_get(d, "fingerprint") : nullptr;
	std::string r = "the recorded plan " + std::string(f && f->kind == SKJ_STR ? f->str : "?");
	skj_free(d);
	return r;
}

/* the settings in words, with where each came from (sk_project_explain's first lines) */
static std::string settings_words(sk_project *p)
{
	std::string devs;
	{ std::lock_guard<std::mutex> l(p->mu); devs = devices_string(p); }
	std::lock_guard<std::mutex> l(p->set_mu);
	std::string s = "Settings:\n  devices: ";
	s += devs.empty() ? std::string("every device found (autodetected)") : devs + " (from " + (p->devices_source.empty() ? std::string("the program") : p->devices_source) + ")";
	s += "\n";
	if (p->is_default) {
		const auto &t = default_target();
		s += "  a graph that names no device runs on: " + (t.first.empty() ? std::string("the reference backend") : t.first) + " (" + t.second
			+ "; a graph or a project that names a backend or device runs there, the reference backend too)\n";
	}
	for (const char *k : SETTING_KEYS) {
		auto it = p->settings.find(k);
		if (it == p->settings.end()) continue;
		s += std::string("  ") + k + ": " + shown(k, it->second.value) + " (from " + it->second.source + ")\n";
	}
	if (!p->settings.count("prefer")) s += "  prefer: not set (the default: speed)\n";
	s += "  the rest: what prefer implies\n";
	return s;
}

/* g attached to p under a name and rank: a copy (sk_project_graph) */
static sk_status project_attach(sk_project *p, const sk_graph *g, const char *name, int rank, sk_graph **out)
{
	if (!p || !g || !out) return fail(SK_E_INVALID_ARGUMENT, "project_attach(): NULL argument");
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

/* ---- round 60: recipes in a project (sk_project_add, sk_project_graph) ---- */

sk_project::~sk_project()
{
	for (auto &r : recipes) {   /* (the recipes forget this project) */
		sk_graph *g = const_cast<sk_graph *>(r.first);
		std::lock_guard<std::mutex> l(g->rt_mu);
		g->added_in.erase(std::remove(g->added_in.begin(), g->added_in.end(), this), g->added_in.end());
	}
}

/* a recipe that goes: its entries in the projects it was added to go with it (sk_graph_release) */
void sk::project_forget_recipe(sk_graph *g)
{
	std::vector<sk_project *> in;
	{ std::lock_guard<std::mutex> l(g->rt_mu); in.swap(g->added_in); }
	for (sk_project *p : in) { std::lock_guard<std::mutex> l(p->mu); p->recipes.erase(g); p->gen = next_project_gen(); }
	std::map<std::pair<const sk_project *, uint64_t>, sk_graph *> rts;
	{ std::lock_guard<std::mutex> l(g->rt_mu); rts.swap(g->runtimes); }
	for (auto &r : rts) sk_graph_release(r.second);   /* (outside the lock: a project they hold may go, and its destructor takes it) */
}

static bool add_key_ok(const std::string &k, const std::string &v, std::string &canon, std::string &why)
{
	canon = v;
	if (v.empty()) return true;
	if (k == "devices" || k == "runs_per_round" || (!k.compare(0, 7, "option.") && k.size() > 7)) {
		if (k == "runs_per_round") { char *end = nullptr; double r = strtod(v.c_str(), &end); if (*end || !(r >= 0)) { why = "runs_per_round is a number, 0 or more, not '" + v + "'"; return false; } }
		return true;
	}
	if (!k.compare(0, 6, "stage.")) {
		size_t dot = k.rfind('.');
		std::string sk = dot > 6 ? k.substr(dot + 1) : "";
		if (sk != "max_batch" && sk != "max_batch_tokens" && sk != "numerics") { why = "'" + k + "' is not stage.<index or device>.<max_batch | max_batch_tokens | numerics>"; return false; }
		return check_setting(sk, v, canon, why);
	}
	for (const char *x : SETTING_KEYS) if (k == x) return check_setting(k, v, canon, why);
	why = "no setting '" + k + "' for a recipe (prefer, matmul_precision, deterministic, fused_kernels, require_kernels, numerics, batching, max_batch, max_batch_tokens, backend, placement, plan, replan, devices, option.<a backend option>, stage.<stage>.<key>, runs_per_round)";
	return false;
}

SK_API sk_status sk_project_add(sk_project *p, sk_graph *recipe, const char *name, int rank, const char *const *kv, size_t n, const char *source)
{
	if (!recipe || (n && !kv)) return fail(SK_E_INVALID_ARGUMENT, "sk_project_add(): NULL argument");
	if (!p) p = default_project();
	if (rank >= 0 && (rank < SK_RANK_BACKGROUND || rank > SK_RANK_INTERACTIVE)) return fail(SK_E_VALUE, "Unknown rank %d (background, normal or interactive)", rank);
	std::string src = source && *source ? source : "sk_project_add()";
	std::vector<std::pair<std::string, std::string>> items;
	for (size_t i = 0; i < n; i++) {
		const char *eq = kv[i] ? strchr(kv[i], '=') : nullptr;
		if (!eq) return fail(SK_E_INVALID_ARGUMENT, "sk_project_add(): '%s' is not key=value", kv[i] ? kv[i] : "(null)");
		std::string k(kv[i], eq - kv[i]), canon, why;
		if (!add_key_ok(k, eq + 1, canon, why)) return fail(SK_E_VALUE, "%s: %s", src.c_str(), why.c_str());
		items.push_back({ k, canon });
	}
	std::string rname;
	double runs = -1;
	{
		std::lock_guard<std::mutex> l(p->mu);
		bool fresh = !p->recipes.count(recipe);
		sk_project::Recipe &r = p->recipes[recipe];
		p->gen = next_project_gen();
		if (name) r.name = name;
		if (rank >= 0) r.rank = rank;
		for (auto &it : items) {
			if (it.first == "runs_per_round") { runs = it.second.empty() ? 0 : strtod(it.second.c_str(), nullptr); continue; }
			if (it.second.empty()) { r.kv.erase(it.first); r.src.erase(it.first); } else { r.kv[it.first] = it.second; r.src[it.first] = src; }
		}
		rname = r.name;
		if (fresh) { std::lock_guard<std::mutex> g(recipe->rt_mu); recipe->added_in.push_back(p); }
	}
	if (runs >= 0) {
		if (rname.empty()) return fail(SK_E_VALUE, "%s: runs per round are a named model's: give the recipe a name", src.c_str());
		return sk_project_set_runs_per_round(p, rname.c_str(), runs);
	}
	return SK_OK;
}

SK_API sk_status sk_project_graph(sk_project *p, const sk_graph *recipe_c, sk_graph **out)
{
	if (!recipe_c || !out) return fail(SK_E_INVALID_ARGUMENT, "sk_project_graph(): NULL argument");
	sk_graph *recipe = const_cast<sk_graph *>(recipe_c);
	if (!p) p = default_project();
	/* (ternary round 6) as the last call for this recipe, the project unchanged since: its answer again (the settings, options and the key
	 * made again cost 11.5 us a call of a Generator's step) */
	const uint64_t pgen = p->gen.load();
	{
		std::lock_guard<std::mutex> l(recipe->rt_mu);
		if (recipe->rt_last_p == p && recipe->rt_last_pgen == pgen) {
			if (recipe->rt_last_self) { sk_graph_retain(recipe); *out = recipe; return SK_OK; }
			auto it = recipe->runtimes.find({ p, recipe->rt_last_gen });
			if (it != recipe->runtimes.end()) { sk_graph_retain(it->second); *out = it->second; return SK_OK; }
		}
	}
	sk_project::Recipe ent;
	bool has;
	std::vector<std::string> targets;
	{
		std::lock_guard<std::mutex> l(p->mu);
		auto it = p->recipes.find(recipe);
		if ((has = it != p->recipes.end())) ent = it->second;
		for (const sk_project::Dev &d : p->devs) if (d.role == SK_ROLE_COMPUTE && d.target != "cpu") targets.push_back(d.target);
	}
	std::map<std::string, sk_project::Setting> set;
	{ std::lock_guard<std::mutex> l(p->set_mu); set = p->settings; }
	auto get = [&](const std::string &k) -> const std::string * {
		auto a = ent.kv.find(k);
		if (a != ent.kv.end()) return &a->second;
		auto b = set.find(k);
		return b != set.end() ? &b->second.value : nullptr;
	};
	const std::string *backend = get("backend"), *placement = get("placement");
	const std::string *dset = get("deterministic"), *pset = get("prefer");
	const bool det = dset ? *dset == "true" : pset && *pset == "accuracy";
	std::vector<std::string> devs, opts;
	bool own_where = ent.kv.count("backend") || ent.kv.count("placement") || ent.kv.count("option.device") || ent.kv.count("option.devices");
	if (!own_where) devs = targets;   /* (the project's devices, unless the recipe says where it runs: round 60, a budget set on a device made a
	                                   * model whose Generator pins it there another graph, and what it had moved off was not brought back) */
	if (ent.kv.count("devices")) {
		devs.clear();
		std::string d = ent.kv["devices"];
		for (size_t a = 0;;) { size_t c = d.find(',', a); std::string t = trim(d.substr(a, c == std::string::npos ? std::string::npos : c - a)); if (!t.empty()) devs.push_back(t); if (c == std::string::npos) break; a = c + 1; }
	}
	std::map<std::string, std::string> om;
	for (auto &e : set) if (!e.first.compare(0, 7, "option.")) om[e.first.substr(7)] = e.second.value;
	for (auto &e : ent.kv) if (!e.first.compare(0, 7, "option.")) om[e.first.substr(7)] = e.second;
	for (auto &e : om) opts.push_back(e.first + "=" + e.second);
	bool spec = backend || placement || !devs.empty() || !opts.empty(), by_default = false;
	if (p->is_default && !spec && !recipe->where_named) {   /* the default project, nothing said where (added with a name or rank or not): the
		                                                     * best device found (default_target()), unless only the reference backend is there */
		const std::string t = det ? default_target_stable() : default_target().first;
		if (!t.empty()) { devs = { t }; spec = true; by_default = true; }
	}
	if (p->is_default && !has && !spec) {
		{ std::lock_guard<std::mutex> l(recipe->rt_mu); recipe->rt_last_p = p; recipe->rt_last_pgen = pgen; recipe->rt_last_self = true; }
		sk_graph_retain(recipe); *out = recipe; return SK_OK;
	}   /* (the default project, nothing said: the recipe's own graph) */
	uint64_t gen;   /* (what its graph is made of: a change to another recipe or to a budget leaves this one's graph, its queue and its counters) */
	{
		std::string sig = ent.name + '\0' + std::to_string(ent.rank) + '\0';
		for (auto &e : ent.kv) sig += e.first + '=' + e.second + '\0';
		sig += '\1';
		for (auto &e : set) sig += e.first + '=' + e.second.value + '\0';
		sig += '\1';
		for (auto &t : devs) sig += t + '\0';
		gen = std::hash<std::string>{}(sig);
	}
	{
		std::lock_guard<std::mutex> l(recipe->rt_mu);
		auto it = recipe->runtimes.find({ p, gen });
		if (it != recipe->runtimes.end()) {
			recipe->rt_last_p = p; recipe->rt_last_pgen = pgen; recipe->rt_last_gen = gen; recipe->rt_last_self = false;
			sk_graph_retain(it->second); *out = it->second; return SK_OK;
		}
	}
	sk_graph *cur = recipe, *ng = nullptr;
	sk_graph_retain(cur);
	sk_status st;
	if (spec) {   /* where it runs: one device pinned ("ggml:ggml-cuda:0": the backend ggml, its device ggml-cuda:0), several placed over */
		std::string be = backend ? *backend : "";
		if (devs.size() == 1 && !placement) {
			size_t c = devs[0].find(':');
			if (c != std::string::npos && backend_find(devs[0].substr(0, c).c_str()) && (be.empty() || be == devs[0].substr(0, c))) {
				be = devs[0].substr(0, c);
				opts.push_back("device=\"" + devs[0].substr(c + 1) + "\"");
				devs.clear();
			}
		}
		{ std::string bad = unknown_option(om, be); if (!bad.empty()) return fail(SK_E_VALUE, "%s", bad.c_str()); }
		std::vector<const char *> ov, dv;
		for (auto &o : opts) ov.push_back(o.c_str());
		for (auto &d : devs) dv.push_back(d.c_str());
		sk_backend_spec sp;
		memset(&sp, 0, sizeof sp);
		sp.struct_size = sizeof sp;
		sp.backend = be.empty() ? "auto" : be.c_str();
		sp.options = ov.data(); sp.noptions = ov.size();
		sp.devices = dv.data(); sp.ndevices = dv.size();
		sp.placement = placement ? placement->c_str() : nullptr;
		st = sk_graph_with_backend(cur, &sp, &ng);
		sk_graph_release(cur);
		if (st != SK_OK) return st;
		cur = ng;
		if (by_default) {   /* (a graph its backend declines falls back: graph.cpp, default_fall_back()) */
			cur->default_soft = true;
			std::string t = det ? default_target_stable() : default_target().first;
			cur->default_dev = t;
			cur->default_cpu = cpu_device_of(t.substr(0, t.find(':')));
			if (cur->default_cpu == t) cur->default_cpu.clear();   /* (the target is a CPU device already) */
		}
	}
	std::vector<std::string> pol, stg;
	for (auto &e : ent.kv) { if (is_policy_setting(e.first)) pol.push_back(e.first + "=" + e.second); else if (!e.first.compare(0, 6, "stage.")) stg.push_back(e.first + "=" + e.second); }
	if (!pol.empty()) {   /* the recipe's own settings: its graph's policy, over the project's */
		std::vector<const char *> kv;
		for (auto &x : pol) kv.push_back(x.c_str());
		st = sk_graph_with_policy(cur, kv.data(), kv.size(), &ng);
		sk_graph_release(cur);
		if (st != SK_OK) return st;
		cur = ng;
	}
	if (!stg.empty()) {
		std::vector<const char *> kv;
		for (auto &x : stg) kv.push_back(x.c_str());
		if ((st = sk_graph_config(cur, kv.data(), kv.size())) != SK_OK) { sk_graph_release(cur); return st; }
	}
	if (!p->is_default || has) {   /* attached: its runs take leases in p under its name and rank */
		st = project_attach(p, cur, ent.name.empty() ? nullptr : ent.name.c_str(), ent.rank, &ng);
		sk_graph_release(cur);
		if (st != SK_OK) return st;
		cur = ng;
	}
	std::map<std::pair<const sk_project *, uint64_t>, sk_graph *> old;
	bool dup;
	{
		std::lock_guard<std::mutex> l(recipe->rt_mu);
		if (recipe->runtimes.size() >= 16) old.swap(recipe->runtimes);   /* (a bound) */
		for (auto it = recipe->runtimes.begin(); it != recipe->runtimes.end();)   /* (p's graphs for settings it no longer has) */
			if (it->first.first == p) { old.insert(*it); it = recipe->runtimes.erase(it); } else ++it;
		sk_graph_retain(cur);
		dup = !recipe->runtimes.insert({ { p, gen }, cur }).second;
		recipe->rt_last_p = p; recipe->rt_last_pgen = pgen; recipe->rt_last_gen = gen; recipe->rt_last_self = false;
	}
	if (dup) sk_graph_release(cur);
	for (auto &r : old) sk_graph_release(r.second);
	*out = cur;
	return SK_OK;
}

SK_API sk_status sk_graph_memory(sk_graph *g, char **json_out)
{
	if (!g || !json_out) return fail(SK_E_INVALID_ARGUMENT, "sk_graph_memory(): NULL argument");
	std::shared_ptr<Compiled> c;
	std::vector<StateRef> st;
	std::vector<const void *> params;
	{
		std::lock_guard<std::mutex> l(g->last_mu);
		c = g->last_c.lock();
		st = g->last_state;
		params = g->last_params;
	}
	Rows rows = rows_of(c, st, params);
	std::string s = "{";
	bool first = true;
	for (auto &e : rows) { s += (first ? "\"" : ",\"") + esc(e.first) + "\":" + row_json(e.second); first = false; }
	*json_out = strdup((s + "}").c_str());
	return SK_OK;
}

SK_API sk_status sk_graph_reside(sk_graph *g, int where)
{
	if (!g) return fail(SK_E_INVALID_ARGUMENT, "sk_graph_reside(): NULL argument");
	if (where < SK_RESIDE_DEVICE || where > SK_RESIDE_SPILL) return fail(SK_E_VALUE, "Unknown residency %d", where);
	std::string spill;
	{ sk_project *p = project_of(g); std::lock_guard<std::mutex> l(p->mu); spill = p->spill; }
	if (where == SK_RESIDE_SPILL && spill.empty()) { const char *t = getenv("TMPDIR"); spill = t && *t ? t : "/tmp"; }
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
			sk_status st = x.first->b.plan_reside(x.first->b.state, x.second, where, spill.c_str());
			if (st != SK_OK) return st;
		}
	}
	refresh(project_of(g));
	if (g->project && g->in_default) refresh(default_project());
	wake_all(project_of(g));
	return SK_OK;
}

SK_API sk_status sk_project_explain(sk_project *p, const sk_graph *recipe, char **text_out)
{
	if (!text_out) return fail(SK_E_INVALID_ARGUMENT, "sk_project_explain(): NULL argument");
	if (!p) p = default_project();
	std::string rw;
	if (recipe) {   /* the recipe: its name, rank and settings with where each came from */
		char *j = nullptr;
		sk_status st = sk_project_settings(p, recipe, &j);
		if (st != SK_OK) return st;
		std::string name;
		int rank = SK_RANK_NORMAL;
		bool has;
		{
			std::lock_guard<std::mutex> l(p->mu);
			auto it = p->recipes.find(recipe);
			if ((has = it != p->recipes.end())) { name = it->second.name; rank = it->second.rank; }
		}
		rw = "\nThis recipe" + (name.empty() ? std::string() : " '" + name + "'") + " (rank " + rank_name(rank) + (has ? ")" : "; attached when first computed)") + ":\n";
		if (skj *doc = skj_parse(j)) {
			for (const skj *e = doc->child; e; e = e->next) {
				const skj *v = skj_get(e, "value"), *src = skj_get(e, "source");
				if (!e->key || !v || v->kind != SKJ_STR || !*v->str) continue;
				rw += std::string("  ") + e->key + ": " + shown(e->key, v->str) + " (from " + (src && src->kind == SKJ_STR && *src->str ? src->str : "?") + ")\n";
			}
			skj_free(doc);
		}
		sk_free_string(j);
		/* (round 103) its pipeline as it ran: per stage its device's time (busy, held back by the gather rule, idle), its rows a pass and where
		 * that comes from, the time its runs spent on the link */
		sk_graph *rt = nullptr;
		char *sj = nullptr;
		if (sk_project_graph(p, recipe, &rt) == SK_OK && sk_graph_stats(rt, &sj) == SK_OK) {
			skj *doc = skj_parse(sj);
			const skj *pl = doc ? skj_get(doc, "pipeline") : nullptr, *sts = pl ? skj_get(pl, "stages") : nullptr;
			if (sts && sts->kind == SKJ_ARR) {
				rw += "  Its pipeline, as it ran (each stage runs what has come to it when its device is free, unless rows due within about a pass make a pass cheaper a token):\n";
				int k = 0;
				for (const skj *st = sts->child; st; st = st->next, k++) {
					auto num = [&](const char *key) { const skj *x = skj_get(st, key); return x && x->kind == SKJ_NUM ? x->num : 0.0; };
					auto str = [&](const char *key) { const skj *x = skj_get(st, key); return x && x->kind == SKJ_STR ? std::string(x->str) : std::string(); };
					char b[600];
					snprintf(b, sizeof b, "    stage %d on %s: %.0f passes, %.1f rows a pass on average (at most %.0f now: %s); busy %.0f%%, waiting for rows on their way %.0f%%, idle %.0f%%; the link %.1f ms (%.0f%% of its runs)\n",
						k, str("device").c_str(), num("passes"), num("mean_rows"), num("rows_a_pass"), str("rows_a_pass_source").c_str(), 100 * num("busy_share"), 100 * num("gather_share"), 100 * num("idle_share"),
						num("link_ms"), 100 * num("link_share"));
					rw += b;
				}
			}
			/* (compiler round 4) the generated kernels of its plans that run as their operations, and why (the backend does not run the kernel:
			 * its group needs more memory than the device gives one; or it is measured slower than its operations there) */
			{
				std::vector<std::pair<std::string, double>> dk;
				const skj *plans = doc ? skj_get(doc, "plans") : nullptr;
				for (const skj *c = plans && plans->kind == SKJ_ARR ? plans->child : nullptr; c; c = c->next) {
					const skj *kd = skj_get(c, "kernels_declined");
					for (const skj *e = kd && kd->kind == SKJ_ARR ? kd->child : nullptr; e; e = e->next) {
						const skj *t = e->kind == SKJ_ARR ? e->child : nullptr, *n = t ? t->next : nullptr;
						if (!t || t->kind != SKJ_STR || !n || n->kind != SKJ_NUM) continue;
						bool have = false;
						for (auto &d : dk) if (d.first == t->str) { d.second = std::max(d.second, n->num); have = true; }
						if (!have) dk.push_back({ t->str, n->num });
					}
				}
				if (!dk.empty()) rw += "  Generated kernels that run as their operations (the id after 'generated kernel' is what SKEIN_KERNEL_DECLINE takes):\n";
				for (size_t q = 0; q < dk.size() && q < 12; q++) { char b[40]; snprintf(b, sizeof b, " (%.0f in a plan)\n", dk[q].second); rw += "    " + dk[q].first + b; }
				if (dk.size() > 12) rw += "    and " + std::to_string(dk.size() - 12) + " more (Project::stats(): kernels_declined)\n";
			}
			skj_free(doc);
		}
		clear_error();
		sk_free_string(sj);
		if (rt) sk_graph_release(rt);
	}
	refresh(p);
	std::string sw = settings_words(p);
	std::lock_guard<std::mutex> l(p->mu);
	std::set<std::string> names;
	for (auto &e : p->holders) names.insert(e.second.name);
	std::map<std::string, std::string> devname;   /* per physical device: a device name of it */
	for (auto &d : p->devs) devname[d.phys] = d.target == "cpu" ? "host memory" : d.target;
	for (auto &e : p->holders) for (auto &r : e.second.rows) devname[r.second.phys] = r.second.device;   /* (a device name over the target: ggml-cuda:0, not ggml:ggml-cuda:0) */
	char b[512];
	snprintf(b, sizeof b, "Project%s: %zu device%s, %zu graph%s of %zu model%s; %" PRIu64 " runs, %" PRIu64 " waited for their turn or for memory, %" PRIu64 " refused; weights moved off a device %" PRIu64 " time%s.\n",
		p->is_default ? " (the default)" : "", devname.size(), devname.size() == 1 ? "" : "s", p->holders.size(), p->holders.size() == 1 ? "" : "s", names.size(), names.size() == 1 ? "" : "s",
		p->leases, p->waited, p->refused, p->evictions, p->evictions == 1 ? "" : "s");
	std::string s = b + sw;
	if (!p->notes.empty()) {
		s += "\nOpened from " + p->folder + "\n";
		for (auto &n : p->notes) s += "  " + n + "\n";
	}
	for (auto &dn : devname) {
		const std::string &phys = dn.first;
		uint64_t cap = p->cap(phys), total = 0;
		for (auto &d : p->devs) if (d.phys == phys) total = d.total;
		for (auto &e : p->holders) for (auto &r : e.second.rows) if (r.second.phys == phys && r.second.total) total = r.second.total;
		Held o = held_on(p, phys, nullptr);
		const bool shared_gpu = phys == "host" && device_is_gpu(dn.second);   /* (round 99: what its backend says, not its name: unified memory) */
		s += "\n" + (phys == "host" && !shared_gpu ? std::string("host memory") : dn.second);
		if (cap != UINT64_MAX) s += ": budget " + gb(cap) + (total ? " of " + gb(total) : std::string());
		else if (total) s += ": no budget (" + gb(total) + ")";
		s += "; held now " + gb(o.weights + o.state + o.working) + " (weights " + gb(o.weights) + ", state " + gb(o.state) + ", working memory " + gb(o.working) + ")";
		if (cap != UINT64_MAX) s += ", free " + gb(cap > o.weights + o.state + o.working ? cap - (o.weights + o.state + o.working) : 0);
		s += "\n";
		const bool gen_cuda = dn.second.rfind("ggml-cuda", 0) == 0;
		if (gen_cuda || dn.second.rfind("ggml-vulkan", 0) == 0) {   /* (bundled Slang) the graph's fused and generated kernels need Slang: on, or off and why */
			const char *vk_on = getenv("SKEIN_VULKAN_KERNELS");   /* (generated kernels on ggml-vulkan are opt in: each splits ggml's graph, see docs/install.md) */
			if (!gen_cuda && !(vk_on && *vk_on && atoi(vk_on) > 0)) s += "  Generated kernels: off, the fused operations run as ggml's own: generated kernels on Vulkan are off; SKEIN_VULKAN_KERNELS=1 turns them on\n";
			else if (sk_kernel_available(gen_cuda ? "cuda" : "spirv") == SK_OK) s += "  Generated kernels: on (Slang compiles them for this device)\n";
			else {
				std::string m = sk_last_error()->message ? sk_last_error()->message : "";
				if (m.compare(0, 19, "generated kernels: ") == 0) m.erase(0, 19);
				s += "  Generated kernels: off, the fused operations run as ggml's own: " + m + "\n";
			}
			clear_error();
		}
		{   /* (round 99) a budget or the plan past what the device had free: said, the placement not changed by it */
			uint64_t fr = free_found(phys), plan = o.weights + o.state + o.working;
			if (fr && cap != UINT64_MAX && cap > fr)
				s += "  Its budget (" + gb(cap) + ") is more than the device had free when Skein found it (" + gb(fr) + "; other processes use the rest): the placement is not changed by this, and a run that needs more than is free fails out of memory there.\n";
			if (fr && plan > fr)
				s += "  What the graphs here are planned to hold (" + gb(plan) + ") is more than the device had free when Skein found it (" + gb(fr) + "): the placement is not changed by this, and a run that needs more than is free fails out of memory there.\n";
		}
		if (phys == "host") s += std::string(shared_gpu ? "  This memory is shared by the CPU and the GPU (unified memory, as on Apple's chips)" : "  This is host memory (the CPU's)") + ": moving weights to host memory frees nothing here. To make room, the project drops weights that are read again from their files"
			+ std::string(p->spill.empty() ? " (it has no spill directory for the others)" : " and writes the others to the spill directory") + ".\n";
		std::map<std::pair<std::string, int>, Holder *> seen;
		for (auto &e : p->holders) {
			bool here = false;
			for (auto &r : e.second.rows) if (r.second.phys == phys) here = true;
			if (here) seen[{ e.second.name, e.second.rank }] = &e.second;
		}
		for (auto &kv : seen) {
			uint64_t w = 0, st = 0, wk = 0, runs = 0, away_file = 0, away_host = 0, away_all = 0, st_off = 0;
			int running = 0;
			bool resident = true;
			std::set<uint64_t> ids;
			std::set<const void *> sts;
			for (auto &e : p->holders) {
				if (e.second.name != kv.first.first || e.second.rank != kv.first.second) continue;
				running += e.second.running; runs += e.second.runs;
				for (auto &r : e.second.rows) {
					if (r.second.phys != phys) continue;
					for (auto &i : r.second.ids) if (ids.insert(i.first).second) {
						w += i.second;
						if (!r.second.resident) {
							away_all += i.second;
							away_file += r.second.drop.count(i.first) ? r.second.drop.at(i.first) : 0;
							away_host += r.second.host.count(i.first) ? r.second.host.at(i.first) : 0;
						}
					}
					if (r.second.ids.empty()) w += r.second.weights;
					if (!r.second.resident) resident = false;
					st += r.second.state;
					for (auto &x : r.second.st) if (p->st_away.count(x.first) && sts.insert(x.first).second) st_off += x.second;
					wk = std::max(wk, r.second.working);
				}
			}
			s += "  '" + kv.first.first + "' (" + rank_name(kv.first.second) + ", " + (running ? "running" : "idle") + ", " + std::to_string(runs) + " run" + (runs == 1 ? "" : "s") + "): ";
			if (resident) s += "weights " + gb(w) + " here";
			else {
				auto sp = p->spilled.find(kv.first.first + "|" + std::to_string(kv.first.second) + "|" + phys);
				uint64_t disk = sp == p->spilled.end() ? 0 : sp->second;
				if (disk) away_host = away_host > disk ? away_host - disk : 0;
				s += "weights " + gb(w) + " moved off (";
				std::string parts;
				if (away_file) parts += gb(away_file) + " read again from its file";
				if (away_host) parts += (parts.empty() ? "" : ", ") + gb(away_host) + " in host memory";
				if (disk) parts += (parts.empty() ? "" : ", ") + gb(disk) + " in the spill directory";
				s += (parts.empty() ? std::string("nothing kept") : parts) + "; its next run brings them back)";
			}
			s += ", state " + gb(st) + (st_off ? " (" + (st_off >= st ? std::string("all of it") : gb(st_off)) + " moved to host memory; its next run brings it back)" : std::string()) + ", working memory " + gb(wk) + "\n";
			{   /* (round 101) what the model's graphs say about a choice made for them (their metadata 'note': a BFloat16 checkpoint's caches in Float16 ...) */
				std::set<std::string> notes;
				for (auto &e : p->holders) if (e.second.name == kv.first.first && e.second.rank == kv.first.second)
					for (const std::string &m : e.first->metadata) if (!m.compare(0, 5, "note=")) notes.insert(m.substr(5));
				for (const std::string &n : notes) s += "    " + n + "\n";
			}
			{   /* round 67: its tables only looked up in, kept in host memory, with their reading rate as measured */
				std::set<const Compiled *> cs;
				for (auto &e : p->holders) {
					if (e.second.name != kv.first.first || e.second.rank != kv.first.second) continue;
					std::shared_ptr<Compiled> c = e.second.c.lock();
					if (!c || !cs.insert(c.get()).second) continue;
					std::string w = c->front ? lookup_front_words(c->front) : c->be == &placer_rec ? placement_lookup_words(c->plan) : std::string();
					w += c->lookup_kept;
					for (size_t a = 0, b2; a < w.size(); a = b2 + 1) { b2 = w.find('\n', a); if (b2 == std::string::npos) b2 = w.size(); s += "    " + w.substr(a, b2 - a) + "\n"; }
				}
			}
		}
	}
	if (!p->arr.empty()) {
		s += "\nArranged (graphs placed over several devices; the fast devices go to the models that run most, then to the higher rank)\n";
		uint64_t all = 0;
		uint64_t nowx = p->leases;
		std::map<std::pair<std::string, int>, uint64_t> recent;
		for (auto &k : p->arr_order) { auto q = p->run_times.find(k); uint64_t n = 0; if (q != p->run_times.end()) for (uint64_t t : q->second) if (nowx - t < sk_project::ARR_WINDOW) n++; recent[k] = n; all += n; }
		for (auto &k : p->arr_order) {
			auto a = p->arr.find(k);
			if (a == p->arr.end()) continue;
			char sc[96];
			auto hi = p->hints.find(k.first);
			if (hi != p->hints.end()) snprintf(sc, sizeof sc, "%g run%s per round (given)", hi->second, hi->second == 1 ? "" : "s");
			else snprintf(sc, sizeof sc, "%" PRIu64 " of the %" PRIu64 " runs among the project's last 256", recent[k], all);
			/* where its placement then put it, when that is not the devices it was given room on: within the room, the placement goes where
			 * it runs fastest (a small graph: often the CPU) */
			std::map<std::string, uint64_t> on;
			std::map<std::string, std::string> dname;
			for (auto &e : p->holders)
				if (e.second.name == k.first && e.second.rank == k.second)
					for (auto &r : e.second.rows) { on[r.second.phys] += r.second.wbytes() + r.second.state + r.second.working; dname[r.second.phys] = r.second.device; }
			bool given_unused = false, any_held = false;
			std::string where;
			for (auto &c : a->second.caps) if (c.first != "host" && c.second > 1 && on.count(c.first) && on[c.first] == 0) given_unused = true;
			for (auto &c : a->second.caps) if (c.first != "host" && c.second > 1 && !on.count(c.first)) given_unused = true;
			for (auto &o : on) if (o.second > 0) { any_held = true; where += (where.empty() ? "" : ", ") + (o.first == "host" ? std::string("the CPU") : dname[o.first]); }
			bool on_given = false;
			for (auto &c : a->second.caps) if (c.first != "host" && c.second > 1 && on.count(c.first) && on[c.first] > 0) on_given = true;
			std::string note = given_unused && !on_given && any_held ? " (its placement put it on " + where + " instead: the best it found within that room)" : "";
			std::string swap_on;
			for (auto &sl : a->second.slot) if (sl.second.how == sk_project::Place::Swap) swap_on = sl.first;
			if (!swap_on.empty()) {   /* what came of swapping it so far: models moved off for it, or none (the device had room when it ran) */
				uint64_t runs = 0, n = p->pushed.count(k) ? p->pushed[k] : 0;
				for (auto &e : p->holders) if (e.second.name == k.first && e.second.rank == k.second) runs += e.second.runs;
				if (n) note += ". So far models were moved off " + std::to_string(n) + " time" + (n == 1 ? "" : "s") + " to make room for it (Events)";
				else if (runs) note += ". So far nothing was moved for it: each time it ran, " + (dname.count(swap_on) ? dname[swap_on] : swap_on) + " had room for it next to the others (it held "
					+ gb(on.count(swap_on) ? on[swap_on] : 0) + " there; the estimates are an upper bound)";
			}
			s += "  '" + k.first + "' (" + rank_name(k.second) + ", " + sc + "): " + a->second.why + note + "\n";
		}
	}
	if (p->evictions >= 4 && p->arr.empty())
		s += "\nModels were moved off and brought back " + std::to_string(p->evictions) + " times. Each of them runs on one device; placed over several (the project's devices, "
			"or add(recipe, devices: ...): a card and the CPU), the project arranges them instead: the model that runs most on the card, the others on the CPU, "
			"nothing moved between turns.\n";
	if (!p->waiting.empty()) {
		s += "\nWaiting now\n";
		auto now = std::chrono::steady_clock::now();
		for (auto &w : p->waiting) {
			auto it = p->holders.find(w.g);
			s += "  '" + (it != p->holders.end() ? it->second.name : std::string("graph")) + "' (" + rank_name(w.rank) + ") for " + w.why + ", " + secs(std::chrono::duration<double>(now - w.since).count()) + " so far\n";
		}
	}
	if (!p->rate.empty()) {
		s += "\nMeasured\n";
		for (auto &r : p->rate) {
			size_t bar = r.first.find('|');
			std::string d = r.first.substr(0, bar), kind = r.first.substr(bar + 1);
			snprintf(b, sizeof b, "%.1f GB/s", r.second / 1e9);
			s += "  bringing weights back to " + (devname.count(d) ? devname[d] : d) + (kind == "spill" ? " from the spill directory: " : " from host memory or their files: ") + b + "\n";
		}
	}
	{   /* (round 97) the copies libskein made by itself so that a computation could read its inputs */
		AutoCopies &a = auto_copies();
		if (a.to_host_for_reference || a.between_devices) s += "\nCopies made to read inputs (this process)\n";
		if (a.to_host_for_reference) {
			snprintf(b, sizeof b, "%" PRIu64 " tensors, %.1f MB", a.to_host_for_reference.load(), a.to_host_for_reference_bytes.load() / 1e6);
			s += "  from devices to host memory for the reference backend: " + std::string(b) + "\n";
		}
		if (a.between_devices) {
			snprintf(b, sizeof b, "%" PRIu64 " tensors, %.1f MB", a.between_devices.load(), a.between_devices_bytes.load() / 1e6);
			s += "  from one device to another's run, through host memory: " + std::string(b) + "\n";
		}
	}
	{   /* (compiler 4, item ii) the kernels and attentions timed on the devices to choose a lowering, and those refused while runs ran, to be timed
		 * when none does: one measurement a key (backend, device, builds, kernel or shape class), however many steps share it */
		uint64_t timed = 0, waiting = 0;
		timing_counts(&timed, &waiting);
		if (timed || waiting) {
			snprintf(b, sizeof b, "%" PRIu64 " measured, %" PRIu64 " waiting for a moment no run runs", timed, waiting);
			s += "\nLowerings timed on the devices (this process)\n  " + std::string(b) + "\n";
		}
		if (g_fusion_passes || g_kernel_compiles) {   /* (compiler 4, item 1+4) a new size of a bounded plan makes neither */
			snprintf(b, sizeof b, "%" PRIu64 " fusion passes, %" PRIu64 " kernel sources compiled", g_fusion_passes.load(), g_kernel_compiles.load());
			s += "\nGraph compilation (this process)\n  " + std::string(b) + "\n";
		}
	}
	s += "\nEvents\n";
	if (p->events.empty()) s += "  none: nothing was moved, nothing waited long, nothing was refused\n";
	for (auto &e : p->events) {
		std::time_t t = std::chrono::system_clock::to_time_t(e.at);
		std::tm tm;
		localtime_r(&t, &tm);
		strftime(b, sizeof b, "%H:%M:%S", &tm);
		s += "  " + std::string(b) + "  " + e.text + "\n";
	}
	s += rw;
	*text_out = strdup(s.c_str());
	return SK_OK;
}

SK_API sk_status sk_project_set_hold_window(sk_project *p, double seconds)
{
	if (!p) return fail(SK_E_INVALID_ARGUMENT, "sk_project_set_hold_window(): NULL argument");
	if (p->is_default) return refuse_default("sk_project_set_hold_window()");
	if (std::isnan(seconds)) return fail(SK_E_INVALID_ARGUMENT, "sk_project_set_hold_window(): seconds is NaN");
	std::lock_guard<std::mutex> l(p->mu);
	p->hold = seconds < 0 ? -1 : seconds;
	return SK_OK;
}

SK_API double sk_project_hold_window(const sk_project *p)
{
	if (!p) return -1;
	std::lock_guard<std::mutex> l(const_cast<sk_project *>(p)->mu);
	return p->hold;
}

SK_API sk_status sk_project_set_lease_timeout(sk_project *p, double seconds)
{
	if (!p) return fail(SK_E_INVALID_ARGUMENT, "sk_project_set_lease_timeout(): NULL argument");
	if (p->is_default) return refuse_default("sk_project_set_lease_timeout()");
	if (!(seconds >= 0) || seconds > 86400 * 365) return fail(SK_E_VALUE, "A lease timeout is a number of seconds, 0 or more (it is %g)", seconds);
	std::lock_guard<std::mutex> l(p->mu);
	p->timeout = seconds;
	return SK_OK;
}

SK_API sk_status sk_project_set_runs_per_round(sk_project *p, const char *name, double runs)
{
	if (!p || !name) return fail(SK_E_INVALID_ARGUMENT, "sk_project_set_runs_per_round(): NULL argument");
	if (!(runs >= 0) || std::isinf(runs)) return fail(SK_E_VALUE, "Runs per round is a number of 0 or more (it is %g for '%s')", runs, name);
	std::lock_guard<std::mutex> l(p->mu);
	if (runs > 0) p->hints[name] = runs; else p->hints.erase(name);
	return SK_OK;
}

SK_API sk_status sk_project_set_movable(sk_project *p, const char *name, int movable)
{
	if (!p) return fail(SK_E_INVALID_ARGUMENT, "sk_project_set_movable(): NULL argument");
	if (p->is_default && !name) return refuse_default("sk_project_set_movable()");
	std::lock_guard<std::mutex> l(p->mu);
	if (!name) p->movable = movable != 0;
	else if (movable) p->movable_models.insert(name);
	else p->movable_models.erase(name);
	return SK_OK;
}

SK_API int sk_project_movable(sk_project *p, const char *name)
{
	if (!p) return 0;
	std::lock_guard<std::mutex> l(p->mu);
	return p->movable || (name && p->movable_models.count(name));
}

SK_API sk_status sk_project_set_cache_dir(sk_project *p, const char *dir)
{
	if (!p) return fail(SK_E_INVALID_ARGUMENT, "sk_project_set_cache_dir(): NULL argument");
	if (p->is_default) return refuse_default("sk_project_set_cache_dir()");
	if (dir && *dir) {
		mkdir(dir, 0755);
		if (access(dir, W_OK) != 0) return fail(SK_E_IO, "The project's cache directory '%s' is not a writable directory", dir);
	}
	std::lock_guard<std::mutex> l(p->mu);
	p->cache_dir = dir ? dir : "";
	return SK_OK;
}

SK_API const char *sk_project_cache_dir(sk_project *p) { return p ? p->cache_dir.c_str() : ""; }

SK_API sk_status sk_project_set_spill(sk_project *p, const char *dir)
{
	if (!p) return fail(SK_E_INVALID_ARGUMENT, "sk_project_set_spill(): NULL argument");
	if (p->is_default) return refuse_default("sk_project_set_spill()");
	if (dir && *dir && access(dir, W_OK) != 0) return fail(SK_E_IO, "The spill directory '%s' is not a writable directory", dir);
	std::lock_guard<std::mutex> l(p->mu);
	p->spill = dir ? dir : "";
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
		/* (cleanup 9) the device's fixed part (a CUDA context): measured once per device and shared by every plan through one backend, so it is
		 * here once and the graphs' rows below leave it out: a reader that sums the graphs no longer counts it once per graph (null: not known) */
		uint64_t fixed = 0;
		bool fixed_known = false;
		for (auto &e : p->holders) for (auto &r : e.second.rows) if (r.second.phys == d.phys) {
			if (!r.second.fixed_unknown) { fixed = std::max(fixed, r.second.fixed); fixed_known = true; }
		}
		snprintf(b, sizeof b, ",\"held\":{\"weights\":%" PRIu64 ",\"state\":%" PRIu64 ",\"working\":%" PRIu64 ",\"total\":%" PRIu64 ",\"fixed\":%s", o.weights, o.state, o.working, o.weights + o.state + o.working,
			fixed_known ? std::to_string(fixed).c_str() : "null");
		s += b;
		s += "}}";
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
		for (auto &r : h.rows) { s += (f2 ? "\"" : ",\"") + esc(r.first) + "\":" + row_json(r.second, false); f2 = false; }
		s += "}}";
		first = false;
	}
	snprintf(b, sizeof b, "],\"leases\":%" PRIu64 ",\"refused\":%" PRIu64 "}", p->leases, p->refused);
	*json_out = strdup((s + b).c_str());
	return SK_OK;
}

/* ---- step 10: the project folder (project.json, the models it refers to, the project's cache: profile, learned speeds, tune.json) ---- */

namespace {

struct CurDev { std::string target, phys, kind; uint64_t total = 0; };

/* the devices of the loaded backends, as targets, with their kind: "cpu", "gpu" (memory of its own) or "unified" (a GPU on host memory) */
std::vector<CurDev> current_devices()
{
	std::vector<CurDev> out;
	for (size_t i = 0; i < backend_count(); i++) {
		BackendRec *be = backend_at(i);
		if (be == &placer_rec || !be->b.devices) continue;
		const sk_backend_device *ds = nullptr;
		size_t n = 0;
		if (backend_devices(be, &ds, &n) != SK_OK) continue;
		for (size_t k = 0; k < n; k++) {
			if (ds[k].flags & SK_DEVICE_UNAVAILABLE) continue;   /* (compiler 4: a saved project's devices are matched to those that started) */
			CurDev d;
			std::string dn = ds[k].name;
			d.target = be->name + ":" + dn;
			d.phys = ds[k].physical_id && *ds[k].physical_id ? ds[k].physical_id : dn;
			d.total = ds[k].memory_bytes ? ds[k].memory_bytes : (ds[k].host_accessible ? host_memory_total() : 0);
			d.kind = ds[k].kind == SK_DEVICE_KIND_CPU || dn == "cpu" ? "cpu" : ds[k].host_accessible ? "unified" : "gpu";   /* (round 99: by its kind, not its name) */
			out.push_back(d);
		}
	}
	return out;
}

const char *kind_words(const std::string &k) { return k == "cpu" ? "the CPU" : k == "unified" ? "a GPU on shared memory" : "a GPU"; }

/* the family of a device by its name: "ggml:ggml-cuda:0" -> "ggml:ggml-cuda" */
std::string family(const std::string &target) { size_t c = target.rfind(':'); return c == std::string::npos ? target : target.substr(0, c); }

bool read_file(const std::string &path, std::string &out)
{
	FILE *f = fopen(path.c_str(), "rb");
	if (!f) return false;
	char chunk[65536];
	size_t n;
	out.clear();
	while ((n = fread(chunk, 1, sizeof chunk, f)) > 0) out.append(chunk, n);
	fclose(f);
	return true;
}

std::string num(double v) { char b[64]; snprintf(b, sizeof b, "%.17g", v); return b; }

} // namespace

SK_API sk_status sk_project_add_model(sk_project *p, const char *name, const char *path, int rank)
{
	if (!p || !name || !path) return fail(SK_E_INVALID_ARGUMENT, "sk_project_add_model(): NULL argument");
	if (rank < SK_RANK_BACKGROUND || rank > SK_RANK_INTERACTIVE) return fail(SK_E_VALUE, "Unknown rank %d (background, normal or interactive)", rank);
	std::error_code ec;
	std::string abs = std::filesystem::absolute(path, ec).lexically_normal().string();   /* (a later save() may run from another directory) */
	std::lock_guard<std::mutex> l(p->mu);
	p->models[name] = { abs.empty() ? std::string(path) : abs, rank };
	return SK_OK;
}

SK_API sk_status sk_project_models(sk_project *p, char **json_out)
{
	if (!p || !json_out) return fail(SK_E_INVALID_ARGUMENT, "sk_project_models(): NULL argument");
	std::lock_guard<std::mutex> l(p->mu);
	std::string s = "{";
	for (auto &m : p->models) {
		auto h = p->hints.find(m.first);
		s += (s.size() > 1 ? ",\"" : "\"") + esc(m.first) + "\":{\"path\":\"" + esc(m.second.path) + "\",\"rank\":\"" + rank_name(m.second.rank) + "\""
			+ (p->movable_models.count(m.first) ? ",\"devices\":\"any\"" : "") + (h != p->hints.end() ? ",\"runs_per_round\":" + num(h->second) : "") + "}";
	}
	*json_out = strdup((s + "}").c_str());
	return SK_OK;
}

SK_API const char *sk_project_folder(sk_project *p) { return p ? p->folder.c_str() : ""; }

SK_API sk_status sk_project_save(sk_project *p, const char *dir, int copy_models)
{
	if (!p) return fail(SK_E_INVALID_ARGUMENT, "sk_project_save(): NULL argument");
	if (p->is_default) return fail(SK_E_VALUE, "The default project is not saved: make a Project, or open a folder");
	std::string d = dir && *dir ? dir : p->folder;
	if (d.empty()) return fail(SK_E_VALUE, "sk_project_save(): no folder (the project was not opened from one: give it)");
	while (d.size() > 1 && d.back() == '/') d.pop_back();
	std::error_code ec;
	std::filesystem::create_directories(d, ec);
	if (access(d.c_str(), W_OK) != 0) return fail(SK_E_IO, "The project folder '%s' is not a writable directory", d.c_str());
	std::string abs = std::filesystem::absolute(d, ec).lexically_normal().string();
	std::unique_lock<std::mutex> l(p->mu);
	std::string cache = p->cache_dir;
	auto models = p->models;
	l.unlock();
	/* the models: paths (relative when inside the folder), or copies in models/ when asked */
	for (auto &m : models) {
		std::filesystem::path src = std::filesystem::absolute(m.second.path, ec).lexically_normal();
		if (copy_models) {
			std::filesystem::path to = std::filesystem::path(abs) / "models" / src.filename();
			if (src != to) {
				std::filesystem::create_directories(to.parent_path(), ec);
				std::filesystem::remove_all(to, ec);
				std::filesystem::copy(src, to, std::filesystem::copy_options::recursive, ec);
				if (ec) return fail(SK_E_IO, "Could not copy the model '%s' from %s to %s: %s", m.first.c_str(), src.c_str(), to.c_str(), ec.message().c_str());
			}
			src = to;
		}
		std::string rel = src.lexically_relative(abs).string();
		m.second.path = !rel.empty() && rel.compare(0, 2, "..") != 0 ? rel : src.string();
	}
	/* the project's cache, when it is elsewhere: its measurements come along */
	if (!cache.empty() && std::filesystem::absolute(cache, ec).lexically_normal() != std::filesystem::path(abs))
		for (const char *f : { "profile.json", "placement-learned.json", "tune.json" })
			if (std::filesystem::exists(std::filesystem::path(cache) / f, ec))
				std::filesystem::copy_file(std::filesystem::path(cache) / f, std::filesystem::path(abs) / f, std::filesystem::copy_options::overwrite_existing, ec);
	l.lock();
	std::string s = "{\n\"skein_project\": 1,\n\"fingerprint\": \"" + esc(profile_fingerprint()) + "\",\n\"lease_timeout\": " + num(p->timeout);
	if (p->hold >= 0) s += ",\n\"hold_window\": " + num(p->hold);
	if (!p->spill.empty()) s += ",\n\"spill\": \"" + esc(p->spill) + "\"";
	s += std::string(",\n\"movable\": ") + (p->movable ? "true" : "false") + ",\n\"devices\": [";
	auto cur = current_devices();
	for (size_t i = 0; i < p->devs.size(); i++) {
		const sk_project::Dev &x = p->devs[i];
		std::string kind = x.target == "cpu" ? "cpu" : "gpu";
		for (auto &c : cur) if (c.target == x.target) kind = c.kind;
		s += std::string(i ? ",\n  " : "\n  ") + "{\"target\": \"" + esc(x.target) + "\", \"physical\": \"" + esc(x.phys) + "\", \"kind\": \"" + kind + "\", \"memory\": " + std::to_string(x.total);
		if (x.budget) s += ", \"budget\": " + std::to_string(x.budget);
		if (x.fraction > 0) s += ", \"fraction\": " + num(x.fraction);
		if (x.reserve) s += ", \"reserve\": " + std::to_string(x.reserve);
		s += std::string(", \"role\": \"") + (x.role == SK_ROLE_OVERFLOW ? "overflow" : "compute") + "\"}";
	}
	s += "\n],\n\"models\": {";
	bool first = true;
	for (auto &m : models) {
		s += std::string(first ? "\n  \"" : ",\n  \"") + esc(m.first) + "\": {\"path\": \"" + esc(m.second.path) + "\", \"rank\": \"" + rank_name(m.second.rank) + "\"}";
		first = false;
	}
	s += "\n},\n\"runs_per_round\": {";
	first = true;
	for (auto &h : p->hints) { s += std::string(first ? "\"" : ", \"") + esc(h.first) + "\": " + num(h.second); first = false; }
	s += "},\n\"movable_models\": [";
	first = true;
	for (auto &m : p->movable_models) { s += std::string(first ? "\"" : ", \"") + esc(m) + "\""; first = false; }
	s += "],\n\"settings\": {";
	{
		std::lock_guard<std::mutex> sl(p->set_mu);
		first = true;
		for (auto &e : p->settings) { s += std::string(first ? "\"" : ", \"") + esc(e.first) + "\": \"" + esc(e.second.value) + "\""; first = false; }
	}
	s += "}\n}\n";
	for (auto &m : models) p->models[m.first].path = (std::filesystem::path(m.second.path).is_absolute() ? std::filesystem::path(m.second.path) : std::filesystem::path(abs) / m.second.path).string();
	p->folder = abs;
	if (p->cache_dir.empty()) p->cache_dir = abs;   /* (its measurements are kept with it from now on) */
	l.unlock();
	std::string tmp = abs + "/project.json.tmp" + std::to_string(getpid());
	FILE *f = fopen(tmp.c_str(), "wb");
	if (!f) return fail(SK_E_IO, "Could not write %s/project.json", abs.c_str());
	bool ok = fwrite(s.data(), 1, s.size(), f) == s.size();
	if (fclose(f) != 0 || !ok || rename(tmp.c_str(), (abs + "/project.json").c_str()) != 0) { unlink(tmp.c_str()); return fail(SK_E_IO, "Could not write %s/project.json", abs.c_str()); }
	return SK_OK;
}

SK_API sk_status sk_project_open(const char *dir, sk_project **out)
{
	if (!dir || !out) return fail(SK_E_INVALID_ARGUMENT, "sk_project_open(): NULL argument");
	sk_project *p = nullptr;
	sk_status st = sk_project_create(&p);
	if (st != SK_OK) return st;
	if ((st = open_into(p, dir, "")) != SK_OK) { sk_project_release(p); return st; }
	*out = p;
	return SK_OK;
}

/* the folder `dir` into the new project p (its settings' source: `source` and the folder; "": the folder) */
static sk_status open_into(sk_project *p, const std::string &dir, const std::string &source)
{
	std::error_code ec;
	std::string abs = std::filesystem::absolute(dir, ec).lexically_normal().string();
	while (abs.size() > 1 && abs.back() == '/') abs.pop_back();
	std::string text;
	if (!read_file(abs + "/project.json", text)) return fail(SK_E_IO, "No project folder at %s (it has no project.json)", abs.c_str());
	skj *doc = skj_parse(text.c_str());
	if (!doc || doc->kind != SKJ_OBJ || !skj_get(doc, "skein_project")) { skj_free(doc); return fail(SK_E_VALUE, "%s/project.json is not a project (no \"skein_project\")", abs.c_str()); }
	std::unique_ptr<skj, void (*)(skj *)> hold_doc(doc, skj_free);
	sk_status st;
	std::vector<std::string> notes;
	std::string src = (source.empty() ? std::string() : source + ": ") + abs + "/project.json";
	const skj *v;
	if ((v = skj_get(doc, "lease_timeout")) && v->kind == SKJ_NUM) p->timeout = v->num;
	if ((v = skj_get(doc, "hold_window")) && v->kind == SKJ_NUM) p->hold = v->num;
	if ((v = skj_get(doc, "movable"))) p->movable = skj_true(v);
	if ((v = skj_get(doc, "spill")) && v->kind == SKJ_STR) {
		if (access(v->str, W_OK) == 0) p->spill = v->str;
		else notes.push_back(std::string("Its spill directory ") + v->str + " is not here: it has none.");
	}
	/* devices: by name, else one of the same family (ggml-cuda), else of the same kind (a GPU, the CPU); budgets as they were (bytes at most the device's memory) */
	auto cur = current_devices();
	std::set<std::string> taken;
	CurDev host_dev; host_dev.target = "cpu"; host_dev.phys = "host"; host_dev.kind = "cpu"; host_dev.total = host_memory_total();
	if ((v = skj_get(doc, "devices")) && v->kind == SKJ_ARR)
		for (const skj *e = v->child; e; e = e->next) {
			const skj *t = skj_get(e, "target"), *ph = skj_get(e, "physical"), *k = skj_get(e, "kind");
			if (!t || t->kind != SKJ_STR) continue;
			std::string target = t->str, kind = k && k->kind == SKJ_STR ? k->str : (target == "cpu" ? "cpu" : "gpu"), phys = ph && ph->kind == SKJ_STR ? ph->str : "";
			uint64_t budget = (uint64_t)skj_int(skj_get(e, "budget"), 0), reserve = (uint64_t)skj_int(skj_get(e, "reserve"), 0), mem = (uint64_t)skj_int(skj_get(e, "memory"), 0);
			const skj *fr = skj_get(e, "fraction"), *ro = skj_get(e, "role");
			double fraction = fr && fr->kind == SKJ_NUM ? fr->num : 0;
			int role = ro && ro->kind == SKJ_STR && !strcmp(ro->str, "overflow") ? SK_ROLE_OVERFLOW : SK_ROLE_COMPUTE;
			const CurDev *to = nullptr;
			if (target == "cpu") to = &host_dev;
			for (auto &c : cur) if (!to && c.target == target && !taken.count(c.target)) to = &c;
			for (auto &c : cur) if (!to && family(c.target) == family(target) && !taken.count(c.target)) to = &c;
			for (auto &c : cur) if (!to && c.kind == kind && !taken.count(c.target)) to = &c;
			if (!to) { notes.push_back(target + " (" + kind_words(kind) + ", " + gb(mem) + ") is not here and no device of its kind is: left out."); continue; }
			taken.insert(to->target);
			if (to->target != target) notes.push_back(target + " (" + kind_words(kind) + ", " + gb(mem) + ") is not here: " + to->target + " (" + kind_words(to->kind) + ", " + gb(to->total) + ") takes its place.");
			else if (!phys.empty() && phys != to->phys && target != "cpu") notes.push_back(target + " is another device here (" + gb(to->total) + "; it was " + gb(mem) + ").");
			if (budget && to->total && budget > to->total) { notes.push_back(to->target + ": its budget of " + gb(budget) + " is more than the device has: " + gb(to->total) + "."); budget = to->total; }
			if ((st = sk_project_set_device(p, to->target.c_str(), budget, fraction, reserve, role)) != SK_OK) return st;
		}
	/* other drivers, or other devices in use than it was measured with: its measurements are not trusted, they are made again here */
	const skj *fp = skj_get(doc, "fingerprint");
	if (fp && fp->kind == SKJ_STR) {
		if (!fingerprint_lacks(fp->str, profile_fingerprint(), &taken).empty()) {   /* (the drivers, or a device in use that it was not measured with) */
			bool moved = false;
			for (const char *f : { "profile.json", "placement-learned.json", "tune.json" })
				if (std::filesystem::exists(abs + "/" + f, ec)) {
					std::filesystem::create_directories(abs + "/stale", ec);
					std::filesystem::rename(abs + "/" + f, abs + "/stale/" + f, ec);
					moved = moved || !ec;
				}
			notes.insert(notes.begin(), std::string("It was saved on other devices or drivers than these") + (moved ? ": its measurements (the device profile, learned speeds, tune.json) were moved to stale/ and are made again here." : "."));
		}
	}
	if ((v = skj_get(doc, "models")) && v->kind == SKJ_OBJ)
		for (const skj *e = v->child; e; e = e->next) {
			const skj *pa = skj_get(e, "path"), *rk = skj_get(e, "rank");
			if (!e->key || !pa || pa->kind != SKJ_STR) continue;
			std::filesystem::path mp = pa->str;
			if (mp.is_relative()) mp = std::filesystem::path(abs) / mp;
			int rank = SK_RANK_NORMAL;
			if (rk && rk->kind == SKJ_STR) rank = !strcmp(rk->str, "background") ? SK_RANK_BACKGROUND : !strcmp(rk->str, "interactive") ? SK_RANK_INTERACTIVE : SK_RANK_NORMAL;
			if (!std::filesystem::exists(mp, ec)) notes.push_back("The model '" + std::string(e->key) + "' is not at " + mp.string() + ".");
			p->models[e->key] = { mp.string(), rank };
		}
	if ((v = skj_get(doc, "runs_per_round")) && v->kind == SKJ_OBJ)
		for (const skj *e = v->child; e; e = e->next) if (e->key && e->kind == SKJ_NUM && e->num > 0) p->hints[e->key] = e->num;
	if ((v = skj_get(doc, "movable_models")) && v->kind == SKJ_ARR)
		for (const skj *e = v->child; e; e = e->next) if (e->kind == SKJ_STR) p->movable_models.insert(e->str);
	if ((v = skj_get(doc, "settings")) && v->kind == SKJ_OBJ)   /* (round 60) */
		for (const skj *e = v->child; e; e = e->next)
			if (e->key && e->kind == SKJ_STR && (st = set_setting(p, e->key, e->str, src)) != SK_OK) return st;
	if (!p->devs.empty()) { std::lock_guard<std::mutex> l(p->set_mu); p->devices_source = src; }
	p->folder = abs;
	p->cache_dir = abs;
	p->notes = notes;
	return SK_OK;
}
