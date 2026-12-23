# Replacement shaders

HLSL of our own for title programs whose translation is the wrong shape: written by hand, or made from
the translation (below, "From a translation"). Each file here,
`<hash>.<stage>.hlsl`, compiles to `target/shader-replace/<hash>.<stage>.dxil`; every run uses the compiled
container in place of the translator's code for that program. The layer finds that folder from its executable's
place (or `shader-replace` beside it, a distribution's). The mechanism, the folder's lookup and what it checks: `crates/larp-gpu/src/shader_replace.rs`.

- `<hash>`: the program's 16 lower-case hex digits (the `hash` the layer's warnings give).
- `<stage>`: `compute`, `pixel`, `vertex` or `mesh` (profiles `cs_6_6`, `ps_6_6`, `vs_6_6`, `ms_6_6`; entry
  `main`).
- Nothing derived from the title's files goes in this folder beyond what the HLSL itself states.

## The view heap's layout

Include `view_heap_layout.hlsli` for the heap's null slot (`NULL_SLOT`), the end of the title's slots
(`TITLE_LIMIT`) and the heap view's slot (`HEAP_VIEW_SLOT`). The view heap has 1,000,000 slots, the last one
null (`larp_shader::emit::VIEW_HEAP_LIMIT`, `VIEW_TITLE_LIMIT`): `LARP_VIEW_HEAP_SIZE` in the include is that
size, and the build passes no definition of its own. When packaging a build, copy all of `target/shader-replace/`, the `.views` and `.interface`
files with the containers.

## The one rule: you replace the code, not the interface

The translation of the program still runs, and the host builds its root signature, fills its user data and
binds its views from **the translation's** binding interface. A replacement may bind any part of that
interface and nothing else. So:

- A program the translator refuses has no translation to take the interface from. Its replacement brings an
  `.interface` file, and the interface is made from the console layout and that file (below, "A program that
  does not translate"); without one the log says "shader replacement not used".
- A replacement cannot bind something the translation does not, with one addition: the host structures a ray
  query traces, which a declaration beside the replacement adds (below, "Ray tracing").
- A program with a file here is translated to read all its views and constants through the view heap, which is
  the interface described below. Other programs have part of them bound directly (`larp_shader::emit::Direct`),
  and a replacement cannot take those bindings.
- What the layer knows of the program's memory writes comes from the console code: write only where the
  console program writes.
- No root signature in the HLSL (`[RootSignature(...)]`): a container with an `RTS0` part is refused.

The interface is printed: the `shader replaced` line (and a `shader replacement refused` line) lists it, for
example

```
user data b0 space0 8 dwords [dword:root parameter/type/dword 0:2/Constants/0 1:2/Constants/1 4:3/Table/0];
root CBVs b space1 []; raw SRVs t space1 [1]; structures t space1 []; raw UAVs u space1 [4]; immediate samplers
s0..s-1 space0
```

## Bindings

### User data: `b0, space0`

```hlsl
cbuffer UserData : register(b0, space0) { uint4 ud[N / 4]; }   // N: the "dwords" of the interface
```

Root constants, `N` dwords (a multiple of 4); declare no more. Dword `i` is the console's user-data dword
`i` (`i + 16` for a program with a spilled user-data table, the structure builder's; `emit/lower.rs`
`user_first`); the dwords the host computes follow the program's own. The interface lists, for each dword
the program reads, the title's root parameter, its type and the dword within it:

| Type in the list | The dword holds |
|---|---|
| `Constants` | the title's root constant |
| `Table` | a CBV/SRV/UAV table: the byte offset of the table's list of host view slots in `t252` times 8 (below, "Descriptors"); a sampler table: the byte offset of its first descriptor in the sampler heap, descriptor index × 16 (the console's sampler descriptor size) |
| `Other(256)` | the view-heap slot of the copies of title memory (`t254`) |
| `Other(257)`, `Other(258)` | low and high 32 bits of the title address of the buffer view at that dword of that table |
| `Other(259)` | the bytes (0 to 15) the raw view bound for that root view begins before the title's address: add it to every byte offset through that view |
| `Other(260)` | the first thread group in x of this part of a dispatch: a 1-D dispatch of more than 65,535 groups runs in parts; add it to `SV_GroupID.x` |
| `Other(261)` + k | not read: names the structure view whose host top level is bound at `t<248+k>` (a substituted walk's, or a declared one: "Ray tracing") |
| `Other(266)` | 0, which a graphics stage adds to the row of every other user-data read (below, "Per stage") |

A dword not in the list is not filled. Constant numbers: `larp_shader::emit::USER_*`,
`emit::sites::USER_RTAS`.

### Descriptors: the heaps, directly indexed

`ResourceDescriptorHeap[i]` and `SamplerDescriptorHeap[i]` (SM 6.6; the root signature has both
`*_HEAP_DIRECTLY_INDEXED` flags).

- **A view table** (CBV/SRV/UAV) is read through its list in `t252 space1` (`ByteAddressBuffer`,
  `SLOT_TABLES`): the descriptor at byte `b` of the table (its address as the console code computes it,
  from `ud[...]` of the `Table` dword) is the view at the heap slot in dword `(ud + b) / 32` of the
  buffer, the dword at byte `((ud + b) >> 5) << 2`. The translation reads it so and clamps the slot to the
  heap's null slot, `min(t252.Load(((ud + b) >> 5) << 2), null)`; read it the same way.
- **A constant view of a table** is no descriptor of its own. Its dword in the list says where its constants
  lie, and they are read as raw bytes (`table_cbv(e, row)` in the files here, `e` the dword unclamped, `row`
  the 16-byte row): with the top bit set, in the heap view (a raw view of the title's graphics heap in place,
  at the heap slot after the null slot that ends the title's slots, `larp_shader::emit::heap_view_slot`;
  606,783 in a heap of 1,000,000 views) at the byte offset `e << 4`; otherwise at byte 0 of the raw view at
  heap slot `e`. A constant view the program picks from the heap by an index it computes is a constant buffer
  view at that slot, as before.
- **A sampler table** keeps the title's descriptor order: the descriptor at byte `o` of the table is at
  index `o / 16`, so `ud[...]` divided by 16, plus the descriptor's place in the table.
- **An index the program computes** into the view heap (a descriptor index read from memory, root type
  `ResourceHeap`) is a title slot: the translation clamps it to the end of the title's slots
  (`larp_shader::emit::VIEW_TITLE_LIMIT`, a null slot) and to the heap's null slot.

The heap has an end: index only what the console code would index (the translation clamps; a replacement
that computes an index has no such clamp unless it writes one).

A buffer in the view heap is viewed as the translation reads it, and must be read the same way:
`ByteAddressBuffer` / `RWByteAddressBuffer` (raw) for every untyped access (dword loads, stores, atomics,
typed-format loads, and indexed ones at index x the console descriptor's stride); `Buffer<float4>` /
`RWBuffer<float4>` for `buffer_load_format` / `buffer_store_format`, except a view the title makes
`R32_UINT` and fills with packed words, read and written as `Buffer<uint>` / `RWBuffer<uint>` so the
bits pass unconverted: the tile list at table 0 +0x780 in `191ecaed66eea3b1`, `b8f3f7979d6bbc50`,
`eae3498e6553afa8` and the four tiled distant-shadow traces (`a1b20bc47e3c9597`, `17829ac71aab4e8d`,
`e8c962358d862e3f`, `afeea48bbb9913ad`). The translations of the shadow and raster classifiers that share this list read it as
uint too (`uint_buffer` in `crates/larp-shader/src/emit/by_hash.rs`). A raw view begins on the 16 bytes at or
below the console view's start: add the slot's shift from `t253` to every byte offset through it, unless the
sum passes 2^32, and take it from a size (`shifted(slot, offset)` in the files here). Texture atomics: `R32_UINT`
(`RWTexture*<uint>`) for 32-bit, `R32G32_UINT` (`RWTexture*<uint2>`) for 64-bit operations.

### Root views: `space1`, register = the title's root parameter index

```hlsl
cbuffer Root2 : register(b2, space1) { ... }            // a root CBV the interface lists
ByteAddressBuffer   r1 : register(t1, space1);          // a root SRV
RWByteAddressBuffer r4 : register(u4, space1);          // a root UAV
```

Root SRVs and UAVs are raw only (`ByteAddressBuffer`, `RWByteAddressBuffer`); anything else is refused. The
title's are one-view tables of a raw view of the host's copy, so a read or write past the copy's size reads
zeros / is dropped; a root view may begin at any byte of title memory, and the raw view on 16 bytes:
`Other(259)` gives the bias.

The layer's own registers in `space1`, bound only when the translation declares them:

| Register | What |
|---|---|
| `t255` | per view-heap slot, the bytes per element of the buffer view there (`SLOT_STRIDES`); bits 30 and 31 mark a typed view of an integer format (`VIEW_SIGNED`, `VIEW_INTEGER`), so a stride is the dword `& 1073741823u` (`VIEW_STRIDE_BITS`); 1073741823 itself marks a constant buffer view (`SLOT_STRIDE_CBV`), 0 no buffer |
| `t253` | per view-heap slot, the bytes (0, 4, 8, 12) the raw buffer view there begins before the console's view (`SLOT_SHIFTS`) |
| `t254`, `u253` | title memory by address: the directory of 64 KiB pages and the fault notes (`SLOT_MEMORY`, `SLOT_FAULTS`; `emit/shader.rs`) |
| `t252` | the lists of host view slots view tables are read through (`SLOT_TABLES`; "Descriptors") |
| `t248`..`t251` | `RaytracingAccelerationStructure`: the host structure for the program's structure view k (`emit::sites::SLOT_RTAS`) |
| `u248`..`u251` | a replacement that declares positions: the instance array of the top level at `t<248+k>` (`crate::rt::SLOT_INSTANCES`) |
| `u254` | a replacement that declares positions: the pool of the triangles' positions (`crate::rt::SLOT_POOL`) |

### Immediate samplers: `s<n>, space0`

`SamplerState s0 : register(s0, space0)` up to the count the interface gives; the host declares them as static
samplers from the console's sampler words. One the translation uses for comparison has a comparison filter:
`SamplerComparisonState`.

## Per stage

- **Compute.** The host dispatches one group per console group, as many as the console asks (`SV_GroupID`
  is the console's group, plus `Other(260)` in x where listed). Keep the console's group size
  (`[numthreads]` of the translated program) unless the program is written to do one console group's work
  with another. Host waves are 32 lanes on this card; `[WaveSize(64)]` needs a host that supports it.
- **Vertex, pixel, mesh.** The signatures must be the translated program's: the same semantics, indices,
  registers, masks and component types (the input layout and the other stage are the title's and the
  translator's). Pixel outputs are plain 32-bit values. A mesh program keeps the console's lanes per group,
  its vertex and primitive maxima, triangles; the host draws `DispatchMesh(x, 1, 1)`. A mismatch shows as
  "host pipeline refused" after the "shader replaced" line.
- **User data in a vertex, pixel or mesh program** is read as the translation reads it: every row but the
  zero dword's own at `row + zero`. The zero dword is the one the interface lists as `Other(266)`, which the
  host sets to 0: with it at dword 17, `#define UD_ZERO (ud[4].y)` and then `ud[2 + UD_ZERO].x`
  (`foliage_mesh_common.hlsli`). NVIDIA's drivers return stale values for some reads of root constants at a
  row the code names, in pixel programs of mesh-shader pipelines (objects drawn black or flashing;
  `larp_shader::emit::USER_ZERO`); a row the driver cannot know when it compiles the program is always right.
  Compute programs read their rows plainly.

## Ray tracing

A host ray query traces `t<248+k> space1` (`k` 0 to 3), a root SRV the host binds at each dispatch to the host
top level of one of the title's structure views (`crate::rt`; a view with no host structure gets an empty top
level, a miss). The translation declares it only for a program listed in `crates/larp-shader/src/emit/sites.rs`
(`TABLE`) whose substitution of the walk succeeded. For any other program
the replacement declares it, in `<hash>.<stage>.views` beside its source (copied beside the container by
the build): one line per structure view,

```
# k  root parameter  dword  [positions]
0 1 24
```

`k` the register `t<248+k>`; the title's root parameter, a descriptor table, and the dword within it at which
the view's descriptor begins (a multiple of 8); `positions`, optional, below ("The hit triangle's positions"). `#` begins a comment. The place is the translation's own: the
console's `s_load_dwordx4` of the view, whose address words the translation reads as user-data dwords of kind
`Other(257)` and `Other(258)` with that root parameter and dword. The layer then adds `t<248+k>` and a user-data
dword of kind `Other(261)` + k (after the translation's last) to the interface, as a substituted walk's
translation has them; the replacement uses

```hlsl
RaytracingAccelerationStructure scene : register(t248, space1);
RayQuery<RAY_FLAG_NONE> q; q.TraceRayInline(scene, flags, mask, ray); ...
```

- A declaration of a view the translation already declares must name the same place; a different one is refused.
- A declaration that does not parse, or with no container beside it, is refused; the container beside a refused
  declaration is not used.
- `t<248+k>` binds only a `RaytracingAccelerationStructure`, and a `RaytracingAccelerationStructure` binds only
  there.
- Title memory by address (`t254`, `u253`) stays bound whether or not the replacement reads it: the interface is
  the translation's.
- A line `heap` says the replacement also traces structures it takes from the view heap by an index
  (`RaytracingAccelerationStructure s = ResourceDescriptorHeap[i]`). A title slot holding a structure view shows
  the host top level at that view's address there, or the empty top level while there is none
  (`crates/larp-gpu/src/rt.rs`). Each bind of such a program keeps what those slots show for its list.
  Index only slots the title wrote with a structure view: any other slot holds another kind of view. An index
  read from memory can name any slot, so test it first with `shows_structure` (`trace_shadow_rays.hlsli`): the
  slot's dword in `t253` (`view_shifts`) is `SHIFT_STRUCTURE` (0x80) only while the slot shows a host structure.
  A slot holding another view, traced, sent AMD RDNA 2's walk to an address of no allocation (page fault or GPU
  hang at the world's first frames).
- A candidate loop (the loop over a query's `Proceed()` that runs the title's code for a non-opaque candidate)
  stops where the console's walk at that site stops: it counts its passes and tests the count against the cap
  the walk tests, with the walk's comparison (a dword the program loads from its constants, or a literal in
  its code), ends the query with `Abort()` there, and gives the code after it the count and the cap flag the
  walk leaves. Each file's header has its sites' caps and the console addresses of their compares.

### The hit triangle's positions

The host keeps, per host bottom level, a copy of its
triangles' positions, and per host top level an instance array (`crates/larp-gpu/src/rt.rs`, `Range`).
A view declared with `positions` adds to the interface:

- `u<248+k> space1`, the instance array of the top level bound at `t<248+k>`: dword i, for `InstanceIndex` i, is the
  pool offset of the copy of the instance's bottom level, or `0xFFFFFFFF` (none: no host structure, or its copy
  refused for want of room);
- `u254 space1`, the pool (one for all views). A copy: dword 0 the geometries G, dwords 1 to G the first triangle
  of each geometry, dword G + 1 the triangles; from byte 4 (G + 2) 36 bytes a triangle, for primitive p of
  geometry g at `4 (G + 2) + 36 (first[g] + p)`: its three vertices' `float3` in the order of the triangle's
  indices, after the geometry's Transform3x4 (the bottom level's space, as `ObjectToWorld3x4` takes it). The
  vertices are decoded as D3D12 reads the build's format (a two-component format's z 0).

Both are root UAVs (`RWByteAddressBuffer`), read only: the pool is written on one list
and read on others, on both queues, so it stays in unordered access. Root views have no bounds: read an
instance array only at an index a committed hit of its own top level gives, and a copy only through its
header (G, and first[g + 1] - first[g] triangles in geometry g). The arrays and copies stay as the top level
and bottom level the dispatch is bound to were built.

A container that reads them but whose `.views` does not declare `positions` is refused at its program's first
use: it binds `u254`, which the host does not declare.

## A program that does not translate

`<hash>.<stage>.interface` beside the source (copied by the build) is used only when the program does not
translate. The interface is then made from the console layout:
- user data: for each `Constants` and `Table` root parameter, dword `d` at index `user_data + d` (the layout's
  user-SGPR, as the translation places it);
- `t252` (the table lists) when a table holds views;
- a root descriptor parameter as the root view `b`, `t` or `u<root parameter> space1` of the kind the program
  reads it as (a root UAV gets no bias dword);

and the file adds, one per line (`#` begins a comment):

```
user 7 group-base                              # Other(260) at user-data dword 7
strides                                        # t255, with the heap's buffer views made ready
sampler 0 00000000 00c00000 18500000 00000000  # s0 from the console's four words (hex); `compare` after them
```

The `.views` structure views follow, as for any replacement. Take the indices and samplers from the translation
of the program changed so that it translates (the "Starting text" of `07c93bfb77fecebb.compute.hlsl` says how).
A program with a spilled user-data table is refused.

## From a translation

Some files here are the translation itself turned into HLSL (dxil-spirv, SPIRV-Cross) with its bindings restored:
`<hash>.compute.hlsl` and `<hash>.compute.views` for a program whose query sites the translator substitutes by
host ray queries (an entry in `crates/larp-shader/src/emit/sites/table.rs`). Such a file reads the user data as
the translation without the entry numbers it, so it is for a build whose table no longer has the entry. The
heap's clamps and the heap view's slot in it are this host's (null slot 999,999). Its header comment is the
reading of the sites, and each `TraceRayInline` is marked with its site. In some, each waterfall loop of the
translation over the wave's textures (the console compiler's loop that serves one texture a pass, by
`v_readfirstlane`) is one read of the lane's own texture.

Others started from the translation without an entry, its walks left in: the starting point of a replacement
converted by hand, as `6d7fe7745ab9c6d8`'s was.

## Compiling

The program's build compiles this folder into `target/shader-replace/` and copies the `.views` declarations
and `.interface` files there (`apps/larp/build.rs`, which says when a file is compiled and with which
dxc and flags), so `cargo build` of the program is enough and a file that fails fails the build. A launch
refuses a source changed since the build. One file by hand, into a folder of one's own:
dxc with the build script's flags (validated, so the container's digest is set, and
reflection stripped). A container compiled without
validation (`-Vd`, digest zero) is accepted: the layer sets the digest native D3D12 checks.

## What the log says

Only problems are logged; each names the file, and the hash and stage once a program is known.

- `shader replacement refused: <why>; the translation is used`: when the folder is read, for each file that is
  misnamed, not a DXIL container, of another stage than its name, or carries a root signature, and for each
  declaration refused; at a program's first use, `it binds <binding>, which the host does not declare` or
  `it declares structure view k at ..., the translation at ...`.
- `shader replacement interface refused: <why>` for an `.interface` file that cannot be used.
- `shader replacements: <why>` with the folder, when it holds nothing usable.
- `shader replacement not used: the program does not translate, and its binding interface comes from the
  translation` for a program that does not translate and has no `.interface` file.
