# Headless JSON-RPC 2.0 API

Start Aetheris in newline-delimited JSON-RPC 2.0 mode over stdin/stdout or TCP:

```bash
./target/release/aetheris --rpc-stdio --world showcase --width 1280 --height 720
./target/release/aetheris --rpc-tcp 127.0.0.1:7878 --world ./worlds/my_world.aeth
```

**Trust model:** Prefer `--rpc-stdio`. TCP accepts only loopback addresses, serves one client at a time and has no authentication. Other local users can issue commands. Never forward the port to an untrusted network. Clients can replace `.png` and `.aethdelta` files anywhere the process can write; suffix checks are not a sandbox.

Each request is one UTF-8 JSON line (1 MiB maximum including newline) with `"jsonrpc": "2.0"`, `"id"`, `"method"`, and optional `"params"`. Oversized lines return `-32600`; invalid UTF-8 returns `-32700`. The next line starts a new request. Ray distances are limited to 1,000,000 blocks and screenshots to 4096 frames. Save explicitly before shutdown; a custom export path does not change the default load path.

## Methods

| Method | Parameters | Description |
|---|---|---|
| `ping` | `{}` | Returns engine name, version, and active GPU name. |
| `world.info` | `{}` | Returns world name, bounds, total blocks, spawn pos, palette size, and edited brick count. |
| `world.get_block` | `{ "x", "y", "z" }` | Returns `block_id` and material `name` at world coordinates. |
| `world.set_block` | `{ "x", "y", "z", "block" }` | Places a block by name or ID, pushing an undo entry. |
| `world.fill_box` | `{ "min": [x,y,z], "max": [x,y,z], "block" }` | Fills an axis-aligned box (volume capped per call). |
| `world.read_region` | `{ "min": [x,y,z], "max": [x,y,z] }` | Reads a flat `y -> z -> x` array of block IDs. |
| `world.raycast` | `{ "origin": [x,y,z], "dir": [x,y,z], "max_dist"?, "hit_water"? }` | Casts a voxel ray and returns hit block, place pos, normal, and distance. |
| `world.undo` | `{}` | Undoes the last edit action. |
| `world.redo` | `{}` | Redoes the last undone edit action. |
| `world.save_edits` | `{ "path"? }` | Saves edits to `.aethdelta` (defaults to the [per-world path](WORLD_FORMATS.md)). |
| `camera.set` | `{ "pos"?, "target"?, "yaw_deg"?, "pitch_deg"?, "fov_deg"? }` | Updates camera position, orientation, and FOV. |
| `environment.set` | `{ "sun_elevation"?, "sun_azimuth"?, "preset"?, "exposure"? }` | Updates sun angles, quality preset (`low`, `medium`, `high`, `ultra`), and exposure. |
| `render.screenshot` | `{ "path", "frames"?, "sse"? }` | Renders `frames` headless frames, writes a PNG to `path`, and returns telemetry. |
| `metrics.get` | `{}` | Returns the latest `TelemetrySnapshot` JSON object. |
| `shutdown` | `{}` | Gracefully stops the RPC server loop. |

## Example

```json
{"jsonrpc":"2.0","id":1,"method":"ping","params":{}}
{"jsonrpc":"2.0","id":2,"method":"camera.set","params":{"pos":[118,62,126],"target":[0,24,0]}}
{"jsonrpc":"2.0","id":3,"method":"render.screenshot","params":{"path":"shot.png","frames":16}}
{"jsonrpc":"2.0","id":4,"method":"shutdown","params":{}}
```
