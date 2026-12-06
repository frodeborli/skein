<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\chat;

/** @internal a Python dict (ordered); PHP arrays that are lists are lists */
final class JDict
{
    public function __construct(public array $items = []) {}
}
