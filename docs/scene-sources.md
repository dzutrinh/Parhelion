# Demo scenes for PARHELION (Cycles-matching path tracer): where to get them

Researched 10 Dec 2026. Nothing was downloaded. File sizes come from HTTP `Content-Length` (HEAD requests), server directory listings, the GitHub API, or the size stated on the page. MB means 10^6 bytes unless marked MiB.

PARHELION context (from `docs/PLAN.md`): done through M4 (Principled BSDF, image textures, normal maps, alpha, all light types, HDRI, light tree, homogeneous and heterogeneous volumes, random-walk SSS, thin film, sheen). M5 is in progress (full Cycles node set including procedural textures, Bump, sized lights, world and volume graphs). Not yet supported: true displacement or subdivision, hair curves, motion blur (M6), and anything that needs Geometry Nodes or particles evaluated before export. Particles and GN are fine if `make_reference_scenes.py` exports evaluated (realised) geometry.

Conversion effort scale used below:
- **Trivial**: open the `.blend` in 5.2, check materials, export.
- **Low**: import into Blender with a built-in importer (glTF/OBJ/PLY), then fix a few materials and set up the world.
- **Medium**: needs a third-party importer (mitsuba-blender), or a material rebuild across many objects (OBJ+MTL, or Blender Internal materials in an old `.blend`).
- **High**: no importer exists (pbrt-v4), or hand rebuild of geometry, lights and camera.

---

## 1. Requested scenes

### 1a. San Miguel 2.0

| Source | URL | Author / licence | Format | Size | Geometry / textures | Conversion to Blender 5.2 | Recommendation |
|---|---|---|---|---|---|---|---|
| McGuire Computer Graphics Archive | https://casual-effects.com/data/ (entry "San Miguel 2.0"); file `https://casual-effects.com/g3d/data10/research/model/San_Miguel/San_Miguel.zip` | Guillermo M. Leal Llaguno (Evolución Visual); 2017 clean-up by Morgan McGuire, Guedis Cardenas, Michael Mara (Williams) and Nicholas Hull (NVIDIA). **CC BY 3.0** | OBJ + MTL + PNG textures (alpha mattes merged into PNGs). Two versions in the zip: the cleaned-up full model and a low-poly real-time version | 523 MB stated; HEAD reports 535,519,642 bytes (511 MiB) | Triangle count not stated on the page (archive lists it as "undefined"). Instancing was flattened. pbrt-v4 copy: 826 PLY meshes and 354 PNGs | **Medium.** Blender's OBJ importer reads MTL and makes Principled materials. Expect to fix alpha (foliage), roughness and specular mapping, and the colour space on non-colour maps. No camera, lights or sky in OBJ, so these must be set up by hand or copied from the pbrt file. The model is large: check import time and memory | **Download** (the best-known large scene; the licence is clear) |
| pbrt-v4-scenes | https://github.com/mmp/pbrt-v4-scenes/tree/master/sanmiguel | Credited to Guillermo M. Leal Llaguno; the README gives no licence | pbrt-v4 (`.pbrt`, 826 `.ply`, 354 `.png`, 2 `.exr`) with 8+ camera variants (courtyard, entry, in-tree, upstairs, balcony-plants, ...) | 456 MB in the folder; the whole repo is about 7.4 GB (no LFS, so use a sparse checkout to fetch only this folder) | as above | **High.** No pbrt-v4 importer for Blender exists. You could import the PLYs and parse the `.pbrt` for transforms, materials and cameras with a custom script | Use only as a reference for camera positions and the sun/sky setup. Take the geometry from McGuire's OBJ |

### 1b. Bitterli "Rendering Resources": Spaceship and Coffee Maker (Stormtroopers is not in this collection)

Page: https://benedikt-bitterli.me/resources/. The file pattern is `https://benedikt-bitterli.me/resources/{tungsten|mitsuba|pbrt-v4}/<name>.zip`. Every scene was built in Tungsten and converted automatically to Mitsuba 3 and pbrt-v4; the page warns that the conversions are approximate. Most scenes started life as **Blender scenes on Blend Swap**, so the original `.blend` is often the easiest way into Blender. Note, though, that Bitterli re-lit and re-materialled them, so the Blend Swap original will not match his reference image.

| Scene | Author / licence | Bitterli formats and sizes | Blend Swap original | glTF conversion (see 1d) | Geometry | Conversion effort | Recommendation |
|---|---|---|---|---|---|---|---|
| **4060.b Spaceship** (`spaceship`) | thecali. **CC0** | Tungsten 10.2 MB, Mitsuba 3 11.6 MB, pbrt-v4 9.9 MB | https://blendswap.com/blend/13489: Blender 2.7x, **Blender Internal** materials, 8.98 MB, CC0 | `scenes/spaceship` in ErfanMo77/gltf-research-scenes | 91 meshes, 457,560 triangles, 15 materials, 0 textures, 5 lights (glTF conversion report) | **Low** with the glTF (extended variant: clearcoat, transmission, IOR, volume, emissive strength), plus the HDR world loaded separately. **Medium** from the Blend Swap file (BI materials need a Cycles rebuild) or from Mitsuba via mitsuba-blender | **Download the glTF**: metals, glass, emissive area lights, env map. CC0 |
| **Coffee Maker** (`coffee`) | cekuhnen. Bitterli lists **CC BY 3.0**; Blend Swap now shows CC-BY 4.0 | Tungsten 5.5 MB, Mitsuba 3 6.2 MB, pbrt-v4 5.6 MB | https://blendswap.com/blend/16368 ("Studio Rendering: Braun KS 20 Coffee Maker"): Blender 2.7x, **Cycles**, 200 KB, CC-BY 4.0 | `scenes/coffee-maker` | 23 meshes, 235,271 triangles, 6 materials, 0 textures, 3 lights | **Trivial to low.** The Blend Swap file is a Cycles studio scene, so open it in 5.2 and check for legacy nodes. The glTF is also low effort | **Download both**: the 200 KB Cycles `.blend` (native Cycles materials) and the glTF (to match Bitterli's reference) |
| **Stormtroopers** | **Not on Bitterli's page.** The likely origin is "Stormtrooper Star Wars VII" by ScottGraham, https://blendswap.com/blend/13953 (it is shown as the "Stormtroopers shot" in the Luz path tracer gallery, https://github.com/themartiano/luz). **CC-BY 4.0**. Star Wars designs are Lucasfilm IP, so use it for internal testing only and do not commit it to a public repo | none | Blender 2.7x, **Blender Internal**, 618 KB, 814 downloads | none | not stated | **Medium.** BI materials and lights must be rebuilt for Cycles (white plastic, black rubber, probably volumetric fog or light shafts) | Optional. It is small, but the IP caveat applies and it needs a material rebuild |

### 1c. Stylised low-poly island diorama (rowing boat, two palm trees, rocks, mint background)

**Identified:** "Tropical scene" by ksyu3d, Blend Swap 29301 (https://blendswap.com/blend/29301), CC BY 4.0. Source: the model credits of knightcrawler25/GLSL-PathTracer (assets/Model Credits.txt), whose README shows it as `Tropical_Island.jpg`; that repo's extra scenes come from a Google Drive archive linked in its README. Size and Blender version not checked yet. The near matches below are superseded.

Earlier search, before the source was known: it is not in Bitterli's resources, not in pbrt-v4-scenes, not in gltf-research-scenes, not in the Blender gallery archive, and not among the Blender demo-file directories that could be listed. Web searches turned up only near matches, none confirmed as this image:
- "Low-Poly Treasure Island", JMArtsDesign (itch.io, CC BY-SA 4.0, .blend; island, boat, clouds): https://jmartsdesign.itch.io/low-poly-treasure-island
- Sketchfab "Low Poly Island" models (CC-BY), e.g. EdwiixGG https://sketchfab.com/3d-models/low-poly-island-5942986ea47e42a2a6e1586d5e795280 and Stefarino https://sketchfab.com/3d-models/low-poly-island-8b80905a12964c469dd4b48e0f23e3d6
- CGTrader free "stylized tropical beach scene" (boat, palm, rock, water; licence not seen): https://www.cgtrader.com/free-3d-models/exterior/landscape/stylized-tropical-beach-scene

To pin it down we need the source of the image: where it was seen, or a reverse-image search. Sketchfab models download as glTF (low effort). Simple flat-shaded low-poly scenes are also easy to model in `make_reference_scenes.py`.

### 1d. Other candidates: Bitterli resources, pbrt-v4-scenes, and a ready-made glTF set

**gltf-research-scenes** (https://github.com/ErfanMo77/gltf-research-scenes, MIT for the tooling, scenes keep their own licences; created Jun 2026, active Dec 2026). It holds glTF 2.0 conversions of 31 scenes, mostly Bitterli's plus a few from pbrt-v4. Each comes in a `core` variant (plain metal/rough) and an `extended` variant (KHR clearcoat, transmission, IOR, volume, specular, emissive_strength, sheen, dispersion, lights_punctual). Area lights become emissive meshes. Infinite lights become a separate `.hdr` that you load as the World; use Blender's Unitless lighting. Hair, fur and curves are dropped. Each scene ships its reference image and a `conversion.yaml` with triangle, material and light counts. Binaries are in **Git LFS** (the repo itself is about 4.6 MB; e.g. `spaceship.bin` is 16.3 MB). This is the lowest-effort route into Blender 5.2, whose glTF importer handles all of these extensions except `KHR_materials_scatter` and `EXT_mesh_gpu_instancing`, which it does not import (check those two).

| Scene (Bitterli name) | Author / licence | Bitterli sizes (T / M3 / pbrt-v4) | Blend Swap original (engine, size, licence now shown) | Features to test | Effort | Recommendation |
|---|---|---|---|---|---|---|
| Cornell Box (`cornell-box`) | Bitterli, CC0 | 3.4 / 3.4 / 3.4 MB | none | diffuse, area light | Low (glTF) | Already covered by PARHELION's own Cornell box. Use only for cross-checking |
| Veach MIS / Bidir / Ajar | Bitterli, CC0 | 2.0 / 3.6 / 9.1 MB (Tungsten) | none | MIS, glossy, indirect-only lighting (Ajar) | Low (glTF) | **Download** veach-mis and veach-ajar: classic stress tests |
| Material Test Ball (`material-testball`) | Bitterli, CC0 | 6.8 / 7.6 / 16.6 MB | none | env map, a single material | Low | Optional |
| Glass of Water | aXel, CC0 | 10.4 / 11.4 / 9.9 MB | blend/10186: 2.6x Cycles, 5.25 MB, CC0 | nested dielectrics, caustics | Low | **Download**: hard dielectric case |
| Contemporary Bathroom (`bathroom`) | Mareck, CC0 | 24.4 / 26.1 / 42.7 MB | blend/13303: 2.7x **Cycles**, 11.2 MB, CC0 | textures, glass, alpha, emissive | Trivial (blend) / Low (glTF) | **Download**: CC0 interior that is Cycles-native |
| Salle de bain (`bathroom2`) | nacimus, CC BY 3.0 | 23.6 / 26.9 / 28.6 MB | blend/12584: 2.6x Cycles, 6.42 MB | coated wood, rough glass, mirrors | Low | Good |
| The White Room (`living-room-2`) | Jay-Artist, CC BY 3.0 | 14.1 / 15.7 / 28.4 MB | blend/5014: 2.6x **Cycles**, 8.61 MB | textured interior, glass | Trivial / Low | **Download**: classic Cycles interior |
| Grey & White Room (`living-room`) | Wig42, CC BY 3.0 | 9.4 / 9.9 / 39.0 MB | blend/13552: 2.7x BI (per Blend Swap), 5.84 MB | leaf cutouts, mirrors, env map (original HDRI removed) | Low (glTF) | Good |
| Country Kitchen (`kitchen`) | Jay-Artist, CC BY 3.0 | 23.3 / 26.6 / 28.4 MB | blend/5156: "Country-Kitchen Cycles", 2.6x, 6.8 MB (Blend Swap's engine field says BI but the description says Cycles; one floor texture is missing) | many textures, glass, metals | Low | **Download**: a standard path-guiding and denoising test |
| Wooden Staircase (`staircase`) | Wig42, CC BY 3.0 | 16.2 / 17.0 / 44.1 MB | blend/14449: 2.7x Cycles, 11.3 MB | wood textures, strong indirect light | Low | Good |
| Modern Hall (`staircase2`) | NewSee2l035, CC BY 3.0 | 5.2 / 5.3 / 10.0 MB | blend/6304: 2.6x BI, 1.05 MB | volumetric glass, disk lights | Low (glTF) | Optional |
| Breakfast Room (`dining-room`) | Wig42, CC BY 3.0 | 8.8 / 29.9 / 15.8 MB | blend/13363: 2.7x BI, 5.87 MB | sun through windows, env map | Low (glTF) | Good (sun and sky interior) |
| Japanese Classroom (`classroom`) | NovaZeeke, CC BY 3.0 | 6.7 / 27.5 / 14.1 MB | blend/13632: 2.7x BI, 9.21 MB | textured wood, sun | Low (glTF) | Optional (Blender's own Classroom is better, see 2b) |
| Modern Living Room (`living-room-3`) | Wig42, CC BY 3.0 | 22.0 / 24.1 / 37.5 MB | not in the glTF set | interior | Medium (mitsuba-blender) | Optional |
| Bedroom | SlykDrako, CC0 | 33.6 / 34.9 / 55.9 MB | Blend Swap 17385 (old id) | interior | Medium (mitsuba-blender; not in the glTF set) | Optional |
| Little Lamp (`lamp`) | UP3D, CC0 | 18.3 / 21.0 / 18.3 MB | blend/6885: Cycles, 3.36 MB (Blend Swap shows CC-BY 4.0) | coated plastic, bulb glass, emissive | Low | Good small product shot |
| Pontiac GTO 67 (`car2`) | thecali, CC0 | 24.6 / 27.6 / 56.6 MB | blend/13575: 2.7x **Cycles**, 5.93 MB, CC0 | car paint, chrome, glass, env map | Trivial / Low | **Download**: tests PARHELION car-paint flakes and clearcoat |
| Old vintage car (`car`) | piopis, CC0 | 15.6 / 17.8 / 24.7 MB | blend/14205: 2.7x Cycles, 1.61 MB, CC0 | clearcoat, chrome | Trivial / Low | Good |
| Victorian House (`house`) | MrChimp2313, CC0 | 22.0 / 47.8 / 24.4 MB | blend/12687: 2.7x BI, 8.18 MB | exterior, glass, sun | Low (glTF) | Optional |
| Dragon | Delatronic, CC BY 3.0 | 13.4 / 15.0 / 13.7 MB | blend/15891: 2.7x Cycles, 1.75 MB | dense mesh, BVH | Low | Optional |
| Teapot / Teapot (full) | Bitterli, CC0 | 5.8 / 6.5 MB (Tungsten) | none | the full variant has a liquid volume | Low | teapot-full is good for volume inside glass |
| Volumetric Caustic / Water Caustic | Bitterli, CC0 | 3.1 / 5.6 MB (Tungsten) | none | caustics through media | Medium (mitsuba-blender; only "cornell-caustic" is in the glTF set) | Optional: a path tracer will converge slowly here; useful as a stress case |
| Hair Curls, Curly/Straight Hair, Fur Ball | Bitterli CC0; Cem Yuksel (CC BY-NC per the badge link) | 8.9 to 62.6 MB | none | hair curves | n/a | **Defer to M6** (hair) |
| Lego Digger / Rover / Mitsuba Material Ball | Heinzelnisse **CC BY-NC 3.0** / vajrablue CC BY 3.0 / Wenzel Jakob (Mitsuba licence) | Mitsuba 3 only: 29.1 / 62.5 / 2.6 MB | Rover: blend/28458 | | Medium (mitsuba-blender) | Skip Lego (NC licence). Rover is optional |

**Importers.** The Mitsuba 3 XML importer is `mitsuba-blender` (https://github.com/mitsuba-renderer/mitsuba-blender). It is a Blender extension for 4.2 and later, with Python 3.13 wheels for 5.1 and later (last release 2025-08, pushed 2026-09). It maps BSDFs to Principled or Cycles nodes. Unsupported plugins come in as error-coloured materials, and procedural Mitsuba textures are not imported. There is no pbrt-v4 importer for Blender.

**pbrt-v4-scenes** (https://github.com/mmp/pbrt-v4-scenes, about 7.4 GB, no LFS, no repo licence). Sizes are per folder from the GitHub tree API:

| Scene | Credit / licence (from README) | Size | Content | Effort into Blender | Recommendation |
|---|---|---|---|---|---|
| barcelona-pavilion | Hamza Cheggour, CC-BY 2.0 | 54 MB | day (HDR sky) and night (area lights) | High (pbrt). The **Blender original is in the Cycles benchmark set** (2b) | Use the Blender version |
| bmw-m6 | tyrant monkey (Blend Swap), CC0 | 72 MB | car paint, env map | Low via gltf-research-scenes `bmw-m6` | Good (glTF) |
| contemporary-bathroom | Mareck, CC0 | 51 MB | same as Bitterli's bathroom | use the Blend Swap or glTF copy | n/a |
| crown | Martin Lubich (glTF set says CC-BY 3.0) | 114 MB | gold, gems, dispersion, pearls | Low via glTF (`crown`, extended: dispersion, iridescence, sheen) | **Download the glTF**: stresses thin film and dispersion |
| head | Infinite Realities, CC-BY 2.0 | 53 MB | skin SSS | glTF uses the draft `KHR_materials_scatter`, which Blender does not import, so the SSS must be rebuilt by hand | Good SSS test after a manual material fix |
| sssdragon | Stanford scan | 117 MB | SSS at three densities | as head | Optional |
| bistro | Amazon Lumberyard (NVIDIA ORCA), CC-BY 4.0 | 1.2 GB | large exterior and interior | Medium: use McGuire's OBJ (2.4 GB, 3.86 M triangles) or NVIDIA ORCA's FBX instead | Later, as a scale test |
| villa | Florent Boyer (no licence stated) | 138 MB | modern interior, daylight and lights-on | High | Skip (no licence) |
| kroken / watercolor | Angelo Ferretti, **CC-BY-ND 2.0** | 3.2 GB / 3.0 GB | complex interiors | High | Skip (ND licence, size) |
| landscape | Laubwerk, CC-BY 4.0 | 1.4 GB | 23k plant instances (3.1 B triangles instanced) | High | Skip for now |
| lte-orb | Yasutoshi Mori, CC-BY 2.0 | 243 MB | material orb | High; Blender material-preview scenes are similar | Optional |
| disney-cloud / explosion / bunny-cloud / smoke-plume | Disney CC-BY-SA 3.0 / OpenVDB samples | 48 / 51 / 99 / 128 MB | NanoVDB volumes | Medium: the original OpenVDB `.vdb` files import into Blender directly. Get the full-resolution Disney cloud from Disney's site rather than the pbrt quarter-resolution NanoVDB | **Good for PARHELION's heterogeneous volumes**: Blender's own VDB import makes this low effort |
| hair, bunny-fur | Cem Yuksel; Poly Haven env | 99 / 121 MB | curves | n/a | Defer to M6 |
| transparent-machines / zero-day | beeple (own terms) | 357 / 437 MB | glass, many emitters | glTF set has transparent-machines (needs `EXT_mesh_gpu_instancing`) | Optional; check beeple's licence |
| sportscar | Yasutoshi Mori, CC-BY 2.0 | 229 MB | measured BRDFs | High (measured BRDFs are not Principled) | Skip. McGuire has a 3.6 MB OBJ "Sports Car", CC BY 4.0 |
| ganesha, killeroos, pbrt-book, dambreak | various / unstated | | | High | Skip |

**Also on McGuire's archive** (OBJ+MTL; info from each `info.js`): Living Room (= Bitterli White Room) 14.2 MB, CC BY 3.0; Fireplace Room (Wig42) 8.9 MB, CC BY 3.0; Salle de Bain 30.1 MB, CC BY 3.0; Bedroom (fhernand) 35.0 MB, CC BY-SA 4.0; BMW (Mike Pan) 6.7 MB, 385k triangles, CC0; Conference Room (Grynberg and Ward) 6.7 MB, 331k triangles, "credit required"; Sports Car 3.6 MB, 301k triangles, CC BY 4.0; Amazon Bistro 2.4 GB, 3.86 M triangles, CC-BY 4.0. Index: https://casual-effects.com/g3d/data10/index.html. Per-model metadata: `https://casual-effects.com/g3d/data10/research/model/<name>/info.js`.

---

## 2. Blender archives

### 2a. https://download.blender.org/archive/gallery/ ("Art Gallery - Blender Institute Archive")

This is not a flat file listing. It is a tree of 14 artist and category folders, each with item pages giving licence, date, MIME type, size and a download link. 128 non-Grease-Pencil pages were crawled. The Grease Pencil samples folder (98 links: 2D drawings and animations) is irrelevant to a path tracer and was skipped. Video-only and image-only items are omitted below. Blender versions are inferred from the publication date unless the page states one. Every file is a pre-2.8 to 3.x `.blend` and will need checking in 5.2.

| Item (path under /archive/gallery/) | File | Size | Licence | Date / Blender | Content and features | PARHELION fit today | Recommendation |
|---|---|---|---|---|---|---|---|
| andy-goralczyk/tiny-mountain/tiny-mountain-blender-file | tiny-mountain-….blend | 112.7 MB | CC-BY | Mar 2017 (2.78) | stylised mountain diorama, Blender Cloud textures | Likely uses displacement or procedural textures; unverified | Maybe; inspect first |
| andy-goralczyk/sci-fi-armour-suit/sci-fi-armor-concept-blender-file | scifi-armor-suit-….zip | 62.3 MB | CC-BY | Jul 2016 (2.77) | hard-surface model, textures, HDRI, render setup | **Good**: image textures and HDRI, Principled-era shading | **Download** |
| andy-goralczyk/rotating-cube-inside-a-blob/…-blender-file | cube-blob-….blend | 209 kB | CC-BY | Mar 2017 | glass or SSS blob around a cube, animated | Good small refraction test | Optional (tiny) |
| andy-goralczyk/bcon-2016-logo/assets/bcon16-packed-blend | bcon16-packed-….blend | 5.1 MB | CC-BY-NC | Jul 2016 | face logo with **fur particles**, packed textures, HDRI at 10 % | Needs hair (M6) | Defer (hair; NC) |
| andy-goralczyk/nishita-sky-demo | sky-texture-demo-….zip | 20.6 MB | CC0 | Aug 2020 (2.90) | Nishita Sky Texture demo | **Good M5 world-graph test** (Sky node) | **Download** when M5 step 7 starts |
| blender-splash-screens/blender-2-77 | splash-pokedstudio-blend-….zip | 20.3 MB | CC-BY-SA | 2.77 | Pokedstudio stylised scene, DOF | Probably OK | Optional |
| blender-splash-screens/blender-2-78 | blender-278-splash-….zip | 129.0 MB | CC-BY | 2.78 (Juri Unt) | procedural, non-destructive workflow | Likely procedural and modifier-heavy | Later (M5) |
| blender-splash-screens/blender-2-79 | splash279-….zip | 90.8 MB | CC-BY-SA | 2.79 (Agent 327) | character, hair likely | Hair | Defer |
| blender-splash-screens/blender-2-80 | blender-2-….blend | 146.9 MB | CC-BY | 2.80 (Spring) | stylised characters, fur, EEVEE/Cycles | Hair | Defer |
| blender-splash-screens/blender-2-81 | thejunkshopsplashscreen-….blend | 412.5 MB | CC-BY | 2.81 (Junk Shop, Alex Treviño) | dense interior, many textures, volumes | **Good production still** (also in the benchmark set) | **Download** (use the benchmark `junkshop`, see 2b) |
| blender-splash-screens/blender-2-82 | blender-282-….blend | 7.0 MB | CC-BY-SA | 2.82 (Tram Station, Dedouze) | stylised, mostly EEVEE-oriented | Check the engine | Optional |
| blender-splash-screens/blender-2-83-lts | blender-283-….blend | 44.3 MB | CC-BY-SA | 2.83 (PartyTug, Ian Hubert) | photo textures, volumetrics, fog | Good textures and volumes | Optional |
| blender-splash-screens/blender-2-90 | foxsplashmain-v015-….blend | 94.1 MB | CC-BY-SA 3.0 | 2.90 (Daniel Bystedt) | fox with fur | Hair | Defer |
| blender-splash-screens/blender-2-91 | blender-2-91-….blend | 104.2 MB | CC-BY-SA 3.0 | 2.91 (Robin Tran, Red Autumn Forest) | forest, scattering, likely particles | Particles | Later |
| blender-splash-screens/blender-2-92 | blender-2-92-….blend | 305.0 MB | CC-BY-SA 4.0 | 2.92 (Joanna Kobierska) | Geometry Nodes scene | GN | Later |
| blender-splash-screens/blender-2-93-lts | still-life-splashscreen-….blend | 7.6 MB | CC-BY | 2.93 (Erindale Woodford) | GN still life, procedural | GN and procedural | M5 later |
| blender-splash-screens/blender-3-0 | blender-3-0-….zip | 115.2 MB | CC-BY | 3.0 (Sprite Fright) | characters, hair toggled by script | Hair | Defer |
| blender-splash-screens/blender-3-1 | blender-3-1-splash-secret-deer-….blend | 94.4 MB | CC-BY-SA | 3.1 (orencloud) | stylised forest and deer, GN | GN | Later |
| blender-splash-screens/blender-3-2 | blender-splash-3-2-v2-….blend | 64.4 MB | CC-BY-SA | 3.2 (Oksana Dobrovolska) | stylised, light linking era | Check | Optional |
| daniel-m-lara-pepeland/easyrigging/* | 3-bones-arm / headtest03 .blend | 7.0 / 17.9 MB | CC-BY | Nov 2016 | rigging demos | n/a | Skip |
| eevee-samples/hatching-shader | eevee-hatching-….blend | 26.6 MB | CC-BY | Jun 2021 | EEVEE NPR shader | n/a (EEVEE) | Skip |
| gleb-alexandrov/attic-close-up | dappled-light-2-76-01-….blend | 71.5 MB | CC-BY | Jan 2016 (2.76) | dappled-light interior | Good lighting test; old materials | Optional |
| gleb-alexandrov/attic | 03-attic-….zip | 141.3 MB | CC-BY | Nov 2015 | attic interior, god rays (volume) | Good volume and indirect test; 2.7x materials | **Consider** |
| gleb-alexandrov/clock | magical-clock-2-77-….blend | 138.5 MB | CC-BY | 2.77 | stylised steampunk clock | Probably procedural and emission | Optional |
| gleb-alexandrov/fog | 04-fog-….zip | 140.6 MB | CC-BY | Nov 2015 | fog volumes | Volume test | Optional |
| gleb-alexandrov/light-trails | 02-traffic-trails-….zip | 9.0 MB | CC-BY | Nov 2015 | emissive splines (curves) | Curves must be converted to mesh | Optional |
| gleb-alexandrov/locomotives | 01-locomotives-….zip | 133.0 MB | CC-BY | Nov 2015 | trains, textures | OK | Optional |
| julien-kaspar/bcon-17-interstitials/* | 3 zips | 171.3 / 125.3 / 168.4 MB | CC-BY | Nov 2017 | animated Suzanne Awards shots | Animation, motion blur | Skip |
| julien-kaspar/primitive-animals/primitive-animals-blend-file | primitive-animals-….blend | 7.3 MB | CC-BY | Jun 2020 (2.83) | stylised animals built from primitives, clean shading | **Good small stylised scene** | **Download** |
| kjartan-tysdal/bob-the-robot-project-files | bob-the-robot-project-files-….zip | 73.1 MB | CC-BY | Apr 2017 | robot, textures, rig, **Principled BSDF** (the page says so) | **Good**: Principled plus image textures | **Download** |
| midge-mantissa-sinnaeve/scape-scenes/scape-001…004 | scape-00x-cc-….blend | 0.6 to 0.7 MB each | 001 CC0, 002 to 004 CC-BY | Oct 2016 | abstract, **Cycles microdisplacement**, HDRI | Needs displacement | Defer (useful later as displacement tests) |
| midge-mantissa-sinnaeve/void/{void,hex,aperture} | .blend | 29.2 / 25.6 / 0.66 MB | CC0 | Feb 2017 | abstract motion-graphics stills | Likely procedural and emission | M5 probes, optional |
| midge-mantissa-sinnaeve/ui-design/ui-001…006 | .blend | 54.2 / 7.8 / 71.1 / 6.2 / 32.7 / 8.7 MB | CC0 | 2017 | emissive UI graphics | Emission and procedural | Optional |
| midge-mantissa-sinnaeve/dataface/dataface-01…06 | .blend | 34.9 / 146.8 / 42.3 / 150.8 / 15.9 / 24.8 MB | CC0 | Jun 2017 | abstract faces | Unknown | Optional |
| midge-mantissa-sinnaeve/rgsimplicity | mantissa-rgs-….zip | 150.1 MB | CC0 | Aug 2017 | sphere-only images (procedural shading, displacement?) | M5 | Optional |
| midge-mantissa-sinnaeve/36-days-of-type-2016 (A-H, I-P, R-Z, numbers), -2017, -2018 | zips | 195.2 / 416.2 / 548.0 / 337.8 / 386.5 MB / 1.2 GB | CC0 | 2016 to 2018 | 36 letter scenes each, motion graphics | Large; mixed features | Skip (size) |
| midge-mantissa-sinnaeve/blender-2-80-release-image | 2-80-release-cloud-….zip | 299.1 MB | CC-BY-NC | Jul 2019 | 8K poster scene | NC licence | Skip |
| midge-mantissa-sinnaeve/suzanne-awards-2018/* | zips | 86.6 MB / 1.0 MB / 3.4 GB / 7.3 kB | CC-BY-NC | Oct 2018 | particle and Alembic shots, edits | n/a | Skip |
| nicolas-fenix/orbital-experiment | orbital-experiment-…-cc0-….zip | 60.9 MB | CC0 | Jul 2016 | particle system and displace modifiers, animation | Particles | Skip |
| nicolas-fenix/the-butterfly-s-sowing | butterfly-s-sowing-…-cc0-….zip | 74.8 MB | CC0 | Jul 2016 | stylised scene, rebuilt CC0 wall material | Probably OK | Optional |
| pablo-dobarro/godette | godette-….blend | 30.8 MB | CC-BY | Jun 2021 | sculpted character | Fine as a mesh test | Optional |
| pablo-vazquez/suzanne-awards-2016-intro-blend-file | flythrough-main-final-….blend | 42.6 MB | CC-BY | Nov 2016 | three animated shots | Animation | Skip |
| sam-van-hulle/bcon19/bcon19-main-poster-blend-file | bcon19-cloud-packed-….blend | 311.0 MB | CC-BY | Oct 2019 | BCON19 poster, packed | Unknown | Optional |
| simon-thommes/nodevember-2019-24-nebula | 24-nebula-upload-….blend | 1.1 MB | CC-BY | Jun 2020 | **procedural volumetric nebula** | **Good M5 volume and procedural probe** | **Download** at M5 step 7 |
| simon-thommes/nodevember-2019-09-microbe-… | 09-microbe-upload-….blend | 32.8 MB | CC-BY | Mar 2020 | procedural **vector displacement** | Displacement | Defer |
| simon-thommes/color-vortex | (video page; .blend is at /demo/color_vortex.blend, 95 kB) | 95 kB | CC-BY | 2.83 | volumetric vortex using Vector Rotate | M5 procedural volume | Download at M5 |

Item pages are at `https://download.blender.org/archive/gallery/<path>/`. The actual files sit at `https://download.blender.org/demo-files/archives/art-gallery/<path>/<file>`.

### 2b. https://www.blender.org/download/demo-files/ (comparison)

The page itself sits behind a Cloudflare JS challenge (HTTP 403 to WebFetch and curl; Wayback Machine was rate-limited), so its licence and author text could not be read. The files are served from open directory listings under https://download.blender.org/demo/, which give names and sizes. Licences below come from the README files, the gallery pages, or (marked "verify") prior knowledge. Check them on the page before redistributing anything.

**Cycles demos (`/demo/cycles/`)**

| File | Size | Credit / licence | Features | PARHELION fit | Recommendation |
|---|---|---|---|---|---|
| lone-monk_cycles_and_exposure-node_demo.blend | 33.5 MB (re-uploaded Oct 2026) | Carlo Bergonzini (Monorender); CC-BY (verify) | archviz exterior, sun and sky, textures | **Good** | **Download** |
| flat-archiviz.blend | 368.0 MB | Blender 2.93-era archviz demo; licence: verify | interior archviz | Good; large | Download later |
| loft.blend | 561.1 MB | 2.93-era archviz demo; licence: verify | interior | Good; very large | Later |
| monster_under_the_bed_sss_demo_by_metin_seven.blend | 78.1 MB | Metin Seven, after Blake Stevenson's concept; CC-BY | random-walk SSS, stylised | **Good SSS test** (PARHELION has random-walk SSS) | **Download** (or use benchmark `monster`) |

**Cycles benchmark scenes (`/release/BlenderBenchmark2.0/scenes/`).** These are the de-facto Cycles test set. All are `.tar.bz2` of `.blend` files and Cycles-native. Licences are from Blender Open Data; verify.

| File | Size | Credit / licence | Features | PARHELION fit | Recommendation |
|---|---|---|---|---|---|
| bmw27.tar.bz2 | 3.6 MB | Mike Pan, CC0 (verify) | car paint, glass, studio | **Excellent** first target | **Download** |
| classroom.tar.bz2 | 68.4 MB | Christophe Seux, CC0 | interior, sun, textures | **Excellent** (also in gltf-research-scenes as `classroom2`, exported from 5.3) | **Download** |
| pavillon_barcelona.tar.bz2 | 16.4 MB | Hamza Cheggour / eMirage, CC-BY | architecture, sky, glass, water | **Good**; the same scene as pbrt-v4's | **Download** |
| monster.tar.bz2 | 76.5 MB | Metin Seven, CC-BY | SSS, fur?, stylised | Check for hair | Download |
| junkshop.tar.bz2 | 352.5 MB | Alex Treviño (2.81 splash), CC-BY | dense interior, volumes, many textures | **Production-still target** for M4/M5 | **Download** |
| fishy_cat.tar.bz2 | 33.1 MB | Manu Järvinen, CC-BY (verify) | **fur** | Hair | Defer (M6) |
| koro.tar.bz2 | 61.2 MB | Blender Studio (Caminandes), CC-BY | **fur**, snow | Hair | Defer |
| victor.tar.bz2 | 243.6 MB | Blender Studio (Gooseberry), CC-BY | hair, characters, heavy | Hair | Defer |
| barbershop_interior.tar.bz2 | 131.5 MB | Blender Studio (Agent 327), CC-BY | interior, hair on characters | Partly | Later |

**Other `/demo/` content (for completeness).**
- `/demo/eevee/` holds EEVEE demos: archiviz 204 MB, race_spaceship 18.4 MB, temple 366 MB, tiger (zip 161 MB, Daniel Bystedt, CC BY-SA), wasp_bot 60.7 MB, mr_elephant 69.2 MB, ember_forest 74.3 MB, tree_creature (v2) 416 MB, wanderer (v2) 276 MB. They are EEVEE-oriented, so materials may rely on EEVEE-only settings. race_spaceship and wasp_bot are possible small Cycles cross-checks.
- `/demo/splash/` holds splash scenes for 2.90 through **5.3**: 5.2 = 141.4 MB, 5.3 = 337.0 MB, 5.1 = 670 MB, 5.0 = 821 MB, 4.5 = 402 MB, 4.3 = 239 MB, 4.2 zip 299 MB, 4.1 = 290 MB, 4.0 = 33.8 MB, 3.6 zip 257 MB, 3.5 = 7.7 MB, 3.4 zip 1.53 GB, 3.3 = 84.9 MB. These are modern-era files (no legacy conversion). Most use GN, hair or procedural shading, so treat them as M5/M6 stretch targets. Check the 5.2 and 4.0 splashes first because they are the smallest.
- `/demo/geometry-nodes/` (about 40 small GN demos), `/demo/physics/`, `/demo/sculpt_mode/` and `/demo/geometry-nodes/simulation/` need GN, simulation or sculpt features. Skip them, except as later probes of exporting realised geometry.
- `/demo/asset-bundles/cube-diorama/cube-diorama-v1.0.0.zip`: 11.6 MB, Blender Studio, CC0. A stylised diorama asset bundle; contents not verified (it is not the island scene as far as can be told).
- `/demo/test/`: old test zips. Includes classroom.zip 70.3 MB, BMW27.blend.zip 3.0 MB, BMW27_2.blend.zip 6.0 MB, pabellon_barcelona_v1.scene_.zip 24.7 MB, cycles_benchmark_20160228.zip 531 MB, and others. These are superseded by the Benchmark 2.0 set.

---

## 3. Recommended download list (ordered by value to PARHELION now)

Each item needs the user's approval before download.

| # | What | URL | Size | Licence | Why |
|---|---|---|---|---|---|
| 1 | BMW27 (Cycles benchmark) | https://download.blender.org/release/BlenderBenchmark2.0/scenes/bmw27.tar.bz2 | 3.6 MB | CC0 (verify) | Native Cycles .blend, the most-cited Cycles scene; car paint and glass |
| 2 | Classroom (Cycles benchmark) | https://download.blender.org/release/BlenderBenchmark2.0/scenes/classroom.tar.bz2 | 68.4 MB | CC0 | Native Cycles interior, sun, textures |
| 3 | Bitterli Spaceship + Coffee Maker (glTF) | https://github.com/ErfanMo77/gltf-research-scenes (`scenes/spaceship`, `scenes/coffee-maker`; Git LFS) | about 16 MB + about 10 MB | CC0 / CC BY 3.0 | Two of the requested scenes, ready for Blender's glTF importer, with references |
| 4 | Coffee Maker original .blend | https://blendswap.com/blend/16368 | 200 KB | CC-BY 4.0 | Native Cycles version of the same scene (may need a free Blend Swap login) |
| 5 | San Miguel 2.0 | https://casual-effects.com/g3d/data10/research/model/San_Miguel/San_Miguel.zip | 535.5 MB (511 MiB) | CC BY 3.0 | The requested large scene. OBJ+MTL needs a material pass |
| 6 | Barcelona Pavilion (benchmark) | https://download.blender.org/release/BlenderBenchmark2.0/scenes/pavillon_barcelona.tar.bz2 | 16.4 MB | CC-BY | Sky, glass, water; also a pbrt-v4 scene, so a cross-renderer check is possible |
| 7 | Junk Shop (benchmark) | https://download.blender.org/release/BlenderBenchmark2.0/scenes/junkshop.tar.bz2 | 352.5 MB | CC-BY | Production still for the M4/M5 end-to-end gate |
| 8 | Monster Under the Bed (SSS demo) | https://download.blender.org/demo/cycles/monster_under_the_bed_sss_demo_by_metin_seven.blend | 78.1 MB | CC-BY | Random-walk SSS check |
| 9 | Lone Monk | https://download.blender.org/demo/cycles/lone-monk_cycles_and_exposure-node_demo.blend | 33.5 MB | CC-BY (verify) | Exterior archviz, sun and sky |
| 10 | gltf-research-scenes extras: veach-mis, veach-ajar, glass-of-water, kitchen, living-room-2, pontiac-gto, crown, bmw-m6 | same repo (sparse checkout plus `git lfs pull --include`) | a few MB to tens of MB each | CC0 / CC BY 3.0 | MIS, dielectric and indirect-light stress tests; clearcoat, flakes, dispersion |
| 11 | Bob the Robot | https://download.blender.org/demo-files/archives/art-gallery/kjartan-tysdal/bob-the-robot-project-files/bob-the-robot-project-files-5f07b79a01dd4534909e168133014aad.zip | 73.1 MB | CC-BY | Principled plus image textures, from the gallery |
| 12 | Sci-fi armour suit | https://download.blender.org/demo-files/archives/art-gallery/andy-goralczyk/sci-fi-armour-suit/sci-fi-armor-concept-blender-file/scifi-armor-suit-cf95ed5453db447a9729417965ea40ca.zip | 62.3 MB | CC-BY | Textures and HDRI |
| 13 | Primitive Animals | https://download.blender.org/demo-files/archives/art-gallery/julien-kaspar/primitive-animals/primitive-animals-blend-file/primitive-animals-05074fdd5c5749ec8f00d3b50d651974.blend | 7.3 MB | CC-BY | Small stylised scene |
| 14 (M5) | Nishita sky demo; Nebula; Color Vortex | gallery `andy-goralczyk/nishita-sky-demo` (20.6 MB zip); `simon-thommes/nodevember-2019-24-nebula` (1.1 MB); https://download.blender.org/demo/color_vortex.blend (95 kB) | | CC0 / CC-BY / CC-BY | Sky node, procedural volumes for M5 step 7 |

**Deferred:** hair and fur scenes (fishy_cat, koro, victor, Bitterli hair and furball, BCON16 logo, 2.80/2.90/3.0 splashes) wait for M6. Displacement scenes (Mantissa scape 001 to 004, microbe) wait for subdivision support.

**Skipped for licence:** Lego Digger (NC), Kroken and Watercolor (ND), Villa (no licence), Mantissa 2.80 release image and Suzanne Awards 2018 (NC).

**Identified later:** the island diorama is Blend Swap 29301 (section 1c). Stormtroopers is only tentatively identified (Blend Swap 13953; Lucasfilm IP caveat).

## Downloaded (10-Dec-2026, approved by the owner)

Raw downloads live in `external/scenes/` (git-ignored); converted scenes will go to `tests/scenes/`.

| Folder | Source | Licence | Contents |
|---|---|---|---|
| `bmw27/` | https://download.blender.org/release/BlenderBenchmark2.0/scenes/bmw27.tar.bz2 | CC0 (verify on Blender's demo-files page) | `bmw27/main.blend`, `background.png` |
| `classroom/` | https://download.blender.org/release/BlenderBenchmark2.0/scenes/classroom.tar.bz2 | CC0 (verify) | `classroom/main.blend` plus linked asset .blend files, textures and `Garage.hdr` |
| `spaceship/` | github.com/ErfanMo77/gltf-research-scenes, `scenes/spaceship` (gltf/ and source/LICENSE.txt, TungstenRender.png) | CC0 ("4060.b Spaceship" by thecali, via Bitterli's resources) | core and extended glTF, 457,560 triangles; conversion.yaml; Tungsten reference |
| `coffee_maker/` | same repo, `scenes/coffee-maker` | CC BY 3.0 (cekuhnen; credit and licence link required) | core and extended glTF, 235,271 triangles; conversion.yaml; Tungsten reference |

Not downloaded: the island ("Tropical scene", Blend Swap 29301, Blender 2.9x Cycles, 56.6 MB, CC-BY 4.0). Blend Swap only serves the file after an in-browser ad check, so it has to be downloaded by hand into `external/scenes/tropical/`.

### Converted (10-Dec-2026)

`tools/make_demo_scenes.py` writes `tests/scenes/demo/<name>.{glb,json}`, `<name>_cycles.exr` and `blend/<name>.blend`:

| Scene | Resolution, spp | Status |
|---|---|---|
| spaceship | 1280x720, 2048 | Matches Cycles (`cycles_demo_spaceship`, block limit 0.008 for caustic noise). World: constant 0.3 grey, the pbrt infinite light. |
| coffee_maker | 800x1000, 2048 | Matches Cycles (`cycles_demo_coffee_maker`). World: black. |
| bmw27 | 960x540, 1024 | Converted; PARHELION renders 3 of 23 materials until M5 steps 4-8 (Anisotropic, Glass, Mix Shader, Displacement, image textures through nodes). |
| classroom | 960x540, 1024 | Converted; 1 of 38 materials until M5 steps 4-8. Uses Cycles clamping (5.5 / 3.0) and Filter Glossy 1.2 in the original, both replaced by the reference settings. |

The glass in both glTF scenes carries `KHR_materials_volume` with no attenuation; PARHELION ignores the extension, which changes nothing here (the imported Volume Absorption has density 0).

Converting Spaceship found a PARHELION bug: on Metal, rays leaving a point near the origin on a huge triangle (Spaceship's 61 m floor) could hit that triangle again, darkening sky-lit floors by about 4%. Fixed with a ray-origin offset that also scales with the triangle's vertex coordinates (`Surface::p_err`, kernel/geometry.h).
