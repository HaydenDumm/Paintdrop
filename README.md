# Paintdrop 0.1

Paintdrop brings the Blarvis live Blender bridge and the DotSculpt 0.3.4 reconstruction engine into one extension. Work in the **Paintdrop** sidebar, run the local command line, or use Codex or Claude Code over MCP. Existing project folders and dotsculpt operator IDs stay compatible.

Build with `python build.py` from this checkout. Install **dist/paintdrop-0.1.0.zip**. Disable the standalone extensions first to avoid duplicate tools. Set your existing profile and asset directory in Paintdrop preferences. Keep the checkout for the MCP server.

## Working with a character

- **New from images** ? Open Build ? Reconstruct or run `paintdrop.cmd Scout reconstruct front.png side.png back.png --height 1.70`. On Linux or macOS run `sh paintdrop.sh`. Use the style skill path for your project's art direction. The [reconstruction guide](sculpt/README.md) covers shape guides, texture projection, rigging, local learning and publishing. Its command examples run inside sculpt/.
- **Already open** ? Select a mesh and ask the assistant to inspect it. Keep working while the numerical worker runs. A polish job uses a local-space sphere, sculpt masks, edge protection, volume-preserving smoothing and checks for face flips and new intersections. Use preview for reversible viewport subdivision. Keep the dense original through review. Apply your polygon budget to an export copy.
- **Reference color and relief** ? Select the material slot. Pick a patch of fabric under even lighting. Crop coordinates are fractions from the top left. The worker calibrates the UV-covered pixels in linear light and enhances local detail. Set weave only for textiles. The optional normal pass needs a matching Non-Color normal image via Normal Map. Use a directly connected sRGB Principled base image, byte maps up to 16 MP, a single active UV tile and a single-user local mesh. Apply creates a new material with packed copies. The error pair measures mean absolute RGB distance between median colors before and after on a 0?255 scale. It says nothing about seam placement or silhouette alignment.
- **Concurrent edits** ? One live worker per session. Applying checks identities, UVs, images, topology and the touched neighborhood as appropriate. Non-overlapping mesh edits survive. Conflicts can restart the job twice before requiring a fresh request. Finish strokes and switch to Object mode to commit geometry. Leave dynamic topology off during live jobs. Pending work expires on file load or when evicted from the four most recent jobs. Save checkpoints as usual. For full reconstruction use a separate project from hand-edited meshes.

## MCP examples

Request `paintdrop_context` with `{"compact":true}` once. Send these to the `paintdrop` tool individually. Use the returned revision with `since` for subsequent inspections and the returned job ID for status or apply. Each submitted change needs its own ID.

```json
{"action":"inspect","object":"Coat"}
{"action":"preview","object":"Coat"}
{"action":"polish","object":"Coat","region":"sleeve","center":[0.3,0,1.2],"radius":0.08,"strength":0.35}
{"action":"status","job":"JOB_ID"}
{"action":"apply","job":"JOB_ID"}
{"action":"texture","object":"Coat","region":"canvas","slot":0,"reference":"C:/art/coat.png","crop":[0.32,0.4,0.38,0.49],"weave":true}
```

Use `cancel` to discard a job. Repeated identical pending requests reuse the job. A ready result stays separate until applied. A rebasing result needs another status and apply. To run a reconstruction step on the open project try `{"action":"stage","stage":"guide"}`.

After the artist approves the result, send `{"action":"feedback","job":"JOB_ID","note":"keep this softness"}`. Do this while the job is still available. For polish, subsequent hand edits influence the learned strength through their projection onto the brush change. The next request with the same action and region uses the rolling defaults unless overridden. This local preference system stores numbers and optional notes in `~/.paintdrop/preferences.json`. Delete the file to reset it. It does not train a neural network.

## What you need

- **Blender 5.0 or newer.** Paintdrop 0.1 was tested on Blender 5.3 for Windows.
- **Codex or Claude Code** with MCP enabled.
- **Python 3** on your PATH. Your client runs Paintdrop's small MCP server with it,
  using only Python's standard library.

## Install

1. **The Blender add-on.** Download `paintdrop-<version>.zip` from this
   repository's **Releases** page (don't unzip it). In Blender, open **Edit >
   Preferences > Get Extensions**, open the dropdown at the top right, choose
   **Install from Disk...** and pick the zip. Then make sure **Paintdrop** is
   ticked under **Add-ons**.
2. **The MCP server.** Register the server with your client using the actual path to your checkout. For Codex, run

   ~~~
   codex mcp add paintdrop -- python C:\path\to\Paintdrop\bridge\paintdrop_mcp.py
   ~~~

   For Claude Code, run

   ```
   claude mcp add --transport stdio --scope user paintdrop -- python C:\path\to\Paintdrop\bridge\paintdrop_mcp.py
   ```

   If `claude` isn't found (for example when you only use the VS Code
   extension), use the Claude Code executable that comes with the extension:
   `%USERPROFILE%\.vscode\extensions\anthropic.claude-code-<version>\resources\native-binary\claude.exe`.
3. **The skill** (recommended). Copy skills/paintdrop to ~/.agents/skills/paintdrop for Codex. It teaches the assistant the fast way to use
   Paintdrop: one context read, then whole requests in one batch. Copy
   `skills/paintdrop` into your Claude Code skills folder, `~/.claude/skills/`
   (on Windows, `%USERPROFILE%\.claude\skills\paintdrop`).

## Use it

1. In Blender, press **N** and open the **Paintdrop** tab. Paintdrop starts its local bridge automatically unless disabled in preferences. The panel defaults to **Codex** and follows the latest identified MCP client. Click the Connect button if the bridge is off.
2. Start a Codex or Claude Code session and ask it to use Paintdrop:
   - *"Use Paintdrop to create a test scene"*: reference tiles, the footprint and a
     scale model, from your profile. The **Test scene** button in the panel does
     the same.
   - *"Put a 4 by 4 plinth down, 0.14 tall, with a 12-sided drum on top and a
     window on each face"*
   - *"Add a purple parapet round the drum and a smoothly rounded dome"*
   - *"Show me the viewport"*
3. The assistant's actions appear in the Paintdrop panel. Use **Ctrl+Z** for scene edits. External files and feedback are separate.

**Voice:** use your system's dictation in Claude Code's input box: **Win+H** on
Windows, or press **Fn** twice on a Mac.

**Saving components.** When Claude Code builds something reusable, a **Save
this new component?** box appears in the Paintdrop panel with a suggested name,
catalog and notes. Edit them and click **Save component**. It's saved as a
Blender asset in `<asset folder>/<family>_kit.blend`. To see it in the Asset
Browser, add the asset folder as a library under **Edit > Preferences >
Assets** (in older Blender versions: **File Paths > Asset Libraries**).

## Project profiles

Out of the box Paintdrop uses generic settings: a 1-unit grid, a simple palette
and its own asset folder. To fit your project, write a profile and choose it
under **Project profile** in Paintdrop's preferences. A profile is a JSON file;
start from [profiles/example.json](profiles/example.json).

| Field | Meaning |
| --- | --- |
| `name` | Your project's name |
| `conventions` | Rules for Claude, one per line: units, style, what to avoid |
| `tile`, `footprint` | Your grid's tile size in Blender units, and a model's default footprint in tiles |
| `road_height` | Optional: the height a platform's top meets the ground at, shown in the test scene |
| `corner_inset` | Optional: models stay inside the corner cut \|x\| + \|y\| <= (width + depth) / 2 - inset |
| `lane_width` | Optional: a lane this wide up to the footprint in the test scene |
| `materials` | Palette: `"key": ["material name", "sRGB hex"]`. Claude picks materials by key |
| `asset_folder` | Your asset libraries, relative to the profile file |
| `default_family` | The library new components go into by default |
| `scale_model` | Optional: `{"file": "x.blend", "object": "name"}`, shown at true size in the test scene |

Paths in a profile are relative to the profile file. Leave out any field to use
its default.

## Good to know

- **Only your computer can connect.** The bridge listens on 127.0.0.1 and
  checks a random token. Its address is in `~/.paintdrop/bridge.json` while it's
  connected.
- **Scripts:** when no tool fits, Claude Code may run a short Blender Python
  script in your scene. Undo works, but save your file before big experiments.
- **Collections:** pieces go into the *Jarvis model* collection. The test scene
  goes into *Jarvis reference*, which is never saved as an asset.
- Claude Code usage counts toward your Claude plan's limits as usual.

## Develop

Run `python build.py` and install the resulting zip after each change. The build stages the engine alongside the live tools. Loading the raw source folder skips that step.

Run `python tests/run_tests.py` for isolated Blender and live worker tests, then `python sculpt/tests/run_tests.py --fresh` for reconstruction tests.

| File | What it does |
| --- | --- |
| `paintdrop/__init__.py` | Preferences, the panel and its buttons, the save box |
| `paintdrop/bridge.py` | Local MCP bridge and modelling rules |
| `paintdrop/session.py` | Runs client calls on Blender's main thread; the panel's log |
| `paintdrop/tools.py` | The tools (schemas and code), including `batch` and `viewport_image` |
| `paintdrop/kit.py` | Materials and mesh builders |
| `paintdrop/profile.py` | Project profiles |
| `paintdrop/library.py`, `paintdrop/merge_asset.py` | Listing, appending and saving assets |
| `paintdrop/reference.py` | The test scene |
| `bridge/paintdrop_mcp.py` | MCP server for Codex and Claude Code |
| `skills/paintdrop/SKILL.md` | AI workflow skill |

## License

GPL-3.0-or-later (see [LICENSE](LICENSE)), as Blender requires of add-ons.
