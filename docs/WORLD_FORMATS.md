# World Formats and Assets

Aetheris supports built-in procedural worlds, streaming `.aeth` archives, non-destructive `.aethdelta` edits, Minecraft imports, and LabPBR resource packs.

## `.aeth` Archive Directory

An `.aeth` world is a directory containing:
- `manifest.json`: world name, integer bounds (`bounds_min`, `bounds_max`), total block count, `max_lod`, `spawn_pos`, and `lod_counts`.
- `palette.json`: block material definitions mapped to `BlockId`.
- `lod_<0..N>.aethidx`: sorted brick index entries (`BrickCoord`, byte offset, byte length).
- `lod_<0..N>.aethpack`: LZ4-compressed `32^3` bricks streamed on demand.
- `edits.aethdelta` (optional): persisted player/RPC voxel edits layered over the archive.
- `sky_zones.json` (optional): cylindrical atmospheric zones (custom sky tint, elevation, dome ceiling clip).
- `bookmarks.json` (optional): saved camera/spawn waypoints shown in the pause/title menu.

## `sky_zones.json` Format

Place a JSON array in `<world>.aeth/sky_zones.json` to define per-region sky domes and CSM clip heights:

```json
[
  {
    "name": "Lower Dome",
    "center_xz": [0.0, 0.0],
    "radius": 900.0,
    "floor_y": -560.0,
    "sky_y": -360.0,
    "zenith_rgb": [0.20, 0.50, 0.90],
    "horizon_rgb": [0.78, 0.90, 1.00],
    "sun_elev_deg": 32.0,
    "sun_scale": 1.0
  }
]
```

Sky zones can be toggled at runtime in the Graphics menu or `[F5]` overlay.

## Minecraft Imports

- **Anvil saves (`.mca`)**: convert a save folder with:
  ```bash
  ./target/release/aetheris --import-mca /path/to/save --aeth-out ./worlds/my_world.aeth
  ```
- **Schematics (`.litematic`, Sponge `.schem` v2/v3)**: load directly via `--world /path/to/build.litematic`.

## LabPBR Resource Packs

Pass `--resource-pack /path/to/pack` (or load it from the menu) to override the procedural `32x32` texture arrays. Aetheris scans `assets/minecraft/textures/block/`, `textures/block/`, or the root directory for `<stem>.png`, `<stem>_n.png`, and `<stem>_s.png`.

## World Discovery

In menu mode, Aetheris scans (in order):
1. `$AETHERIS_WORLDS_DIR`
2. `$XDG_DATA_HOME/aetheris/worlds` (`~/.local/share/aetheris/worlds`)
3. `/usr/share/aetheris/worlds`
4. `./output` and `./worlds`
