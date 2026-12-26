//! Block identifiers, shapes, dynamic Minecraft blockstate mapping, and GPU material table.

use ahash::AHashMap;
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

/// Compact 16-bit voxel block identifier (`0` is always Air).
#[derive(
    Copy, Clone, Debug, Default, Eq, PartialEq, Hash, Ord, PartialOrd, Serialize, Deserialize,
)]
#[repr(transparent)]
pub struct BlockId(pub u16);

impl BlockId {
    pub const AIR: Self = Self(0);
    pub const STONE: Self = Self(1);
    pub const CASTLE_BRICK: Self = Self(2);
    pub const CARVED_MARBLE: Self = Self(3);
    pub const DARK_SLATE_ROOF: Self = Self(4);
    pub const GRASS: Self = Self(5);
    pub const DIRT: Self = Self(6);
    pub const TIMBER_PLANK: Self = Self(7);
    pub const GOLD_TRIM: Self = Self(8);
    pub const OBSIDIAN_TRIM: Self = Self(9);
    pub const MOSSY_STONE: Self = Self(10);
    pub const GLASS: Self = Self(11);
    pub const WATER: Self = Self(12);
    pub const CRYSTAL_CYAN: Self = Self(13);
    pub const LANTERN_WARM: Self = Self(14);
    pub const LEAVES: Self = Self(15);

    #[inline]
    pub const fn is_air(self) -> bool {
        self.0 == 0
    }
}

/// Geometric shape at LOD0 for non-cubic Minecraft block states.
#[derive(Copy, Clone, Debug, Default, Eq, PartialEq, Hash, Serialize, Deserialize)]
pub enum BlockShape {
    #[default]
    FullCube,
    Slab {
        top: bool,
    },
    Stair {
        /// `0 = North (-Z), 1 = South (+Z), 2 = East (+X), 3 = West (-X)`
        facing: u8,
        top: bool,
    },
    WallOrFence {
        /// `bit 0 = N, bit 1 = S, bit 2 = E, bit 3 = W, bit 4 = up_post`
        mask: u8,
    },
    PaneOrBar {
        /// `bit 0 = N, bit 1 = S, bit 2 = E, bit 3 = W`
        mask: u8,
    },
    SmallDeco,
    Cross,
}

/// Procedural texture synthesis pattern for a material layer (`0..15`).
#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize, Deserialize)]
pub enum TexturePattern {
    Empty,
    StoneNoise,
    BrickMortar,
    MarbleVeins,
    SlateShingles,
    GrassTop,
    DirtSpeckle,
    WoodPlanks,
    GoldFiligree,
    ObsidianGlass,
    MossyStone,
    FrostedGlass,
    WaterRipples,
    CrystalFacets,
    LanternLattice,
    FoliageLeaf,
}

/// CPU-side material definition for rendering, meshing, and LOD salience.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MaterialDef {
    pub id: BlockId,
    pub name: String,
    pub mc_state: String,
    pub base_color: [f32; 3],
    pub roughness: f32,
    pub metallic: f32,
    pub emissive: [f32; 3],
    pub tex_top: u16,
    pub tex_side: u16,
    pub tex_bottom: u16,
    pub is_opaque: bool,
    pub is_water: bool,
    pub shape: BlockShape,
    pub salience: f32,
    pub pattern_kind: TexturePattern,
}

/// GPU-aligned material record uploaded to the voxel material SSBO (`std430`, 48 bytes).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct MaterialGpu {
    pub base_color_roughness: [f32; 4],
    pub emissive_metallic: [f32; 4],
    /// `(tex_top, tex_side, tex_bottom, flags)` where `bit 0 = is_water`, `bit 1 = is_glass`,
    /// `bit 2 = foliage`, `bit 3 = cutout`, `bits 4..5 = log axis (0:Y, 1:X, 2:Z)`.
    pub tex_and_flags: [u32; 4],
}

/// Serializable palette manifest saved inside `.aeth` archives.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PaletteManifest {
    pub entries: Vec<MaterialDef>,
}

/// Registry holding built-in and dynamically imported Minecraft blockstate materials.
#[derive(Clone, Debug)]
pub struct MaterialRegistry {
    materials: Vec<MaterialDef>,
    mc_index: AHashMap<String, BlockId>,
}

impl Default for MaterialRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl MaterialRegistry {
    pub fn new() -> Self {
        let mut reg = Self {
            materials: Vec::with_capacity(64),
            mc_index: AHashMap::new(),
        };
        let builtins = [
            (
                BlockId::AIR,
                "air",
                "minecraft:air",
                [0.0, 0.0, 0.0],
                1.0,
                0.0,
                [0.0, 0.0, 0.0],
                0,
                0,
                0,
                false,
                false,
                0.0,
                TexturePattern::Empty,
            ),
            (
                BlockId::STONE,
                "stone",
                "minecraft:stone",
                [0.48, 0.50, 0.53],
                0.88,
                0.0,
                [0.0, 0.0, 0.0],
                1,
                1,
                1,
                true,
                false,
                1.0,
                TexturePattern::StoneNoise,
            ),
            (
                BlockId::CASTLE_BRICK,
                "castle_brick",
                "minecraft:stone_bricks",
                [0.64, 0.62, 0.58],
                0.80,
                0.0,
                [0.0, 0.0, 0.0],
                2,
                2,
                2,
                true,
                false,
                1.4,
                TexturePattern::BrickMortar,
            ),
            (
                BlockId::CARVED_MARBLE,
                "carved_marble",
                "minecraft:smooth_quartz",
                [0.88, 0.87, 0.83],
                0.42,
                0.0,
                [0.0, 0.0, 0.0],
                3,
                3,
                3,
                true,
                false,
                1.8,
                TexturePattern::MarbleVeins,
            ),
            (
                BlockId::DARK_SLATE_ROOF,
                "dark_slate_roof",
                "minecraft:deepslate_tiles",
                [0.20, 0.24, 0.30],
                0.62,
                0.05,
                [0.0, 0.0, 0.0],
                4,
                4,
                4,
                true,
                false,
                2.6,
                TexturePattern::SlateShingles,
            ),
            (
                BlockId::GRASS,
                "grass",
                "minecraft:grass_block[snowy=false]",
                [0.36, 0.58, 0.24],
                0.92,
                0.0,
                [0.0, 0.0, 0.0],
                5,
                6,
                6,
                true,
                false,
                1.6,
                TexturePattern::GrassTop,
            ),
            (
                BlockId::DIRT,
                "dirt",
                "minecraft:dirt",
                [0.42, 0.30, 0.20],
                0.95,
                0.0,
                [0.0, 0.0, 0.0],
                6,
                6,
                6,
                true,
                false,
                1.0,
                TexturePattern::DirtSpeckle,
            ),
            (
                BlockId::TIMBER_PLANK,
                "timber_plank",
                "minecraft:oak_planks",
                [0.54, 0.37, 0.22],
                0.76,
                0.0,
                [0.0, 0.0, 0.0],
                7,
                7,
                7,
                true,
                false,
                1.8,
                TexturePattern::WoodPlanks,
            ),
            (
                BlockId::GOLD_TRIM,
                "gold_trim",
                "minecraft:gold_block",
                [0.95, 0.76, 0.28],
                0.24,
                0.92,
                [0.0, 0.0, 0.0],
                8,
                8,
                8,
                true,
                false,
                3.2,
                TexturePattern::GoldFiligree,
            ),
            (
                BlockId::OBSIDIAN_TRIM,
                "obsidian_trim",
                "minecraft:obsidian",
                [0.14, 0.13, 0.19],
                0.35,
                0.25,
                [0.0, 0.0, 0.0],
                9,
                9,
                9,
                true,
                false,
                2.5,
                TexturePattern::ObsidianGlass,
            ),
            (
                BlockId::MOSSY_STONE,
                "mossy_stone",
                "minecraft:mossy_cobblestone",
                [0.40, 0.49, 0.36],
                0.90,
                0.0,
                [0.0, 0.0, 0.0],
                10,
                10,
                1,
                true,
                false,
                1.3,
                TexturePattern::MossyStone,
            ),
            (
                BlockId::GLASS,
                "glass",
                "minecraft:glass",
                [0.72, 0.88, 0.96],
                0.10,
                0.05,
                [0.0, 0.0, 0.0],
                11,
                11,
                11,
                false,
                false,
                1.5,
                TexturePattern::FrostedGlass,
            ),
            (
                BlockId::WATER,
                "water",
                "minecraft:water[level=0]",
                [0.10, 0.42, 0.56],
                0.08,
                0.0,
                [0.0, 0.0, 0.0],
                12,
                12,
                12,
                false,
                true,
                2.0,
                TexturePattern::WaterRipples,
            ),
            (
                BlockId::CRYSTAL_CYAN,
                "crystal_cyan_emissive",
                "minecraft:sea_lantern",
                [0.35, 0.88, 0.98],
                0.18,
                0.10,
                [1.4, 4.6, 6.2],
                13,
                13,
                13,
                true,
                false,
                6.0,
                TexturePattern::CrystalFacets,
            ),
            (
                BlockId::LANTERN_WARM,
                "lantern_warm_emissive",
                "minecraft:glowstone",
                [0.98, 0.78, 0.42],
                0.45,
                0.15,
                [5.5, 3.3, 1.2],
                14,
                14,
                14,
                true,
                false,
                6.0,
                TexturePattern::LanternLattice,
            ),
            (
                BlockId::LEAVES,
                "leaves",
                "minecraft:oak_leaves[distance=7,persistent=true,waterlogged=false]",
                [0.24, 0.48, 0.20],
                0.88,
                0.0,
                [0.0, 0.0, 0.0],
                15,
                15,
                15,
                true,
                false,
                2.4,
                TexturePattern::FoliageLeaf,
            ),
        ];

        for (
            id,
            name,
            mc_state,
            base_color,
            roughness,
            metallic,
            emissive,
            tex_top,
            tex_side,
            tex_bottom,
            is_opaque,
            is_water,
            salience,
            pattern_kind,
        ) in builtins
        {
            debug_assert_eq!(reg.materials.len(), id.0 as usize);
            reg.mc_index.insert(mc_state.to_string(), id);
            reg.materials.push(MaterialDef {
                id,
                name: name.to_string(),
                mc_state: mc_state.to_string(),
                base_color,
                roughness,
                metallic,
                emissive,
                tex_top,
                tex_side,
                tex_bottom,
                is_opaque,
                is_water,
                shape: BlockShape::FullCube,
                salience,
                pattern_kind,
            });
        }
        reg.mc_index
            .insert("minecraft:cave_air".to_string(), BlockId::AIR);
        reg.mc_index
            .insert("minecraft:void_air".to_string(), BlockId::AIR);
        reg
    }

    pub fn from_manifest(mut manifest: PaletteManifest) -> Self {
        let mut mc_index = AHashMap::with_capacity(manifest.entries.len());
        for entry in &mut manifest.entries {
            // Old archives persisted the plank and foliage fallbacks. Keep their block IDs.
            apply_mc_surface(entry);
            mc_index.insert(entry.mc_state.clone(), entry.id);
        }
        mc_index.insert("minecraft:air".to_string(), BlockId::AIR);
        mc_index.insert("minecraft:cave_air".to_string(), BlockId::AIR);
        mc_index.insert("minecraft:void_air".to_string(), BlockId::AIR);
        Self {
            materials: manifest.entries,
            mc_index,
        }
    }

    pub fn to_manifest(&self) -> PaletteManifest {
        PaletteManifest {
            entries: self.materials.clone(),
        }
    }

    /// Register or look up an arbitrary Minecraft block state (`"minecraft:stone_bricks"` or
    /// `"minecraft:oak_stairs[facing=north,half=bottom,...]"`), preserving exact `mc_state`.
    pub fn register_mc_state(&mut self, mc_state: &str) -> BlockId {
        if let Some(&id) = self.mc_index.get(mc_state) {
            return id;
        }
        let (raw_name, props_str) = match mc_state.split_once('[') {
            Some((n, rest)) => (n, rest.trim_end_matches(']')),
            None => (mc_state, ""),
        };
        let short_name = raw_name.strip_prefix("minecraft:").unwrap_or(raw_name);

        if matches!(
            short_name,
            "air" | "cave_air" | "void_air" | "light" | "barrier" | "structure_void"
        ) {
            self.mc_index.insert(mc_state.to_string(), BlockId::AIR);
            return BlockId::AIR;
        }

        if self.materials.len() >= u16::MAX as usize {
            return BlockId::STONE;
        }

        let props = parse_props(props_str);
        let shape = infer_shape(short_name, &props);
        let (
            base_color,
            roughness,
            metallic,
            emissive,
            tex_top,
            tex_side,
            tex_bottom,
            is_opaque,
            is_water,
            salience,
            pattern_kind,
        ) = classify_mc_material(short_name, &props, shape);

        let id = BlockId(self.materials.len() as u16);
        let mut material = MaterialDef {
            id,
            name: short_name.to_string(),
            mc_state: mc_state.to_string(),
            base_color,
            roughness,
            metallic,
            emissive,
            tex_top,
            tex_side,
            tex_bottom,
            is_opaque,
            is_water,
            shape,
            salience,
            pattern_kind,
        };
        apply_mc_surface(&mut material);
        self.materials.push(material);
        self.mc_index.insert(mc_state.to_string(), id);
        id
    }

    #[inline]
    pub fn get(&self, id: BlockId) -> &MaterialDef {
        self.materials
            .get(id.0 as usize)
            .unwrap_or(&self.materials[0])
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.materials.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.materials.is_empty()
    }

    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = &MaterialDef> {
        self.materials.iter()
    }

    /// Build GPU-ready SSBO table matching `BlockId` indices.
    pub fn to_gpu_table(&self) -> Vec<MaterialGpu> {
        self.materials
            .iter()
            .map(|m| {
                let mut flags = 0u32;
                if m.is_water {
                    flags |= 1;
                }
                if m.name.contains("glass") || m.name.contains("ice") {
                    flags |= 2;
                }
                if !m.name.contains("grass_block")
                    && !m.name.contains("moss_block")
                    && (m.name.contains("leaves")
                        || m.name.contains("fern")
                        || m.name.contains("flower")
                        || m.name.contains("tulip")
                        || m.name.contains("poppy")
                        || m.name.contains("dandelion")
                        || m.name.contains("allium")
                        || m.name.contains("orchid")
                        || m.name.contains("azalea")
                        || m.name.contains("blossom")
                        || m.name.contains("vine")
                        || m.name.contains("wheat")
                        || m.name.contains("crop")
                        || m.name.contains("lily")
                        || m.name.contains("seagrass")
                        || m.name.contains("kelp")
                        || m.name.contains("bush")
                        || m.name.contains("sapling")
                        || m.name.contains("short_grass")
                        || m.name.contains("tall_grass")
                        || m.name == "grass")
                {
                    flags |= 4;
                }
                if m.shape == BlockShape::Cross {
                    flags |= 4 | 8;
                }
                if log_stem(&m.name).is_some() {
                    flags |= match m.mc_state.split_once('[').and_then(|(_, p)| {
                        p.trim_end_matches(']')
                            .split(',')
                            .find_map(|s| s.strip_prefix("axis="))
                    }) {
                        Some("x") => 16,
                        Some("z") => 32,
                        _ => 0,
                    };
                }
                MaterialGpu {
                    base_color_roughness: [
                        m.base_color[0],
                        m.base_color[1],
                        m.base_color[2],
                        m.roughness,
                    ],
                    emissive_metallic: [m.emissive[0], m.emissive[1], m.emissive[2], m.metallic],
                    tex_and_flags: [
                        m.tex_top as u32,
                        m.tex_side as u32,
                        m.tex_bottom as u32,
                        flags,
                    ],
                }
            })
            .collect()
    }
}

pub const PLANTS: &[&str] = &[
    "poppy",
    "dandelion",
    "blue_orchid",
    "allium",
    "azure_bluet",
    "red_tulip",
    "orange_tulip",
    "white_tulip",
    "pink_tulip",
    "oxeye_daisy",
    "cornflower",
    "lily_of_the_valley",
    "wither_rose",
    "torchflower",
    "open_eyeblossom",
    "closed_eyeblossom",
    "pink_petals",
    "wildflowers",
    "short_grass",
    "fern",
    "rose_bush_bottom",
    "rose_bush_top",
    "peony_bottom",
    "peony_top",
    "lilac_bottom",
    "lilac_top",
    "sunflower_bottom",
    "sunflower_top",
    "tall_grass_bottom",
    "tall_grass_top",
    "large_fern_bottom",
    "large_fern_top",
    "pitcher_plant_bottom",
    "pitcher_plant_top",
];
pub const LOGS: &[&str] = &[
    "oak_log",
    "spruce_log",
    "birch_log",
    "jungle_log",
    "acacia_log",
    "dark_oak_log",
    "mangrove_log",
    "cherry_log",
    "pale_oak_log",
    "crimson_stem",
    "warped_stem",
];
pub const PLANT_START: usize = 16;
pub const LOG_START: usize = PLANT_START + PLANTS.len();

pub fn extra_texture_stems() -> impl Iterator<Item = String> {
    PLANTS
        .iter()
        .map(|s| s.to_string())
        .chain(LOGS.iter().flat_map(|stem| {
            [
                stem.to_string(),
                format!("{stem}_top"),
                format!("stripped_{stem}"),
                format!("stripped_{stem}_top"),
            ]
        }))
}

fn log_stem(name: &str) -> Option<(usize, bool, bool)> {
    let bare = name.strip_prefix("stripped_").unwrap_or(name);
    let (species, kind) = bare.rsplit_once('_')?;
    if !matches!(kind, "wood" | "log" | "stem" | "hyphae") {
        return None;
    }
    let idx = LOGS
        .iter()
        .position(|s| s.rsplit_once('_').unwrap().0 == species)?;
    Some((idx, bare != name, matches!(kind, "wood" | "hyphae")))
}

fn apply_mc_surface(m: &mut MaterialDef) {
    let (state, props) = m.mc_state.split_once('[').unwrap_or((&m.mc_state, ""));
    let name = state.strip_prefix("minecraft:").unwrap_or(state);
    if let Some((idx, stripped, bark_only)) = log_stem(name) {
        m.tex_side = (LOG_START + idx * 4 + usize::from(stripped) * 2) as u16;
        m.tex_top = m.tex_side + u16::from(!bark_only);
        m.tex_bottom = m.tex_top;
        m.base_color = [1.; 3];
        return;
    }
    let name = if name == "grass" { "short_grass" } else { name };
    let part = if props
        .trim_end_matches(']')
        .split(',')
        .any(|p| p == "half=upper")
    {
        "_top"
    } else {
        "_bottom"
    };
    if let Some(index) = PLANTS
        .iter()
        .position(|&s| s == name || s.strip_suffix(part) == Some(name))
    {
        m.shape = BlockShape::Cross;
        m.is_opaque = false;
        m.base_color = [1.; 3];
        m.tex_side = (PLANT_START + index) as u16;
        m.tex_top = m.tex_side;
        m.tex_bottom = m.tex_side;
        m.pattern_kind = TexturePattern::FoliageLeaf;
    }
}

fn parse_props(props_str: &str) -> Vec<(&str, &str)> {
    if props_str.is_empty() {
        return Vec::new();
    }
    props_str
        .split(',')
        .filter_map(|pair| pair.split_once('='))
        .collect()
}

fn prop_val<'a>(props: &[(&'a str, &'a str)], key: &str) -> Option<&'a str> {
    props.iter().find(|(k, _)| *k == key).map(|(_, v)| *v)
}

fn infer_shape(name: &str, props: &[(&str, &str)]) -> BlockShape {
    if name.ends_with("_slab") {
        let typ = prop_val(props, "type").unwrap_or("bottom");
        if typ == "double" {
            return BlockShape::FullCube;
        }
        return BlockShape::Slab { top: typ == "top" };
    }
    if name.ends_with("_stairs") {
        let facing = match prop_val(props, "facing").unwrap_or("north") {
            "south" => 1,
            "east" => 2,
            "west" => 3,
            _ => 0,
        };
        let top = prop_val(props, "half").unwrap_or("bottom") == "top";
        return BlockShape::Stair { facing, top };
    }
    if name.ends_with("_wall") || name.ends_with("_fence") {
        let mut mask = 0u8;
        let conn = |k: &str| {
            matches!(
                prop_val(props, k),
                Some("true") | Some("low") | Some("tall")
            )
        };
        if conn("north") {
            mask |= 1;
        }
        if conn("south") {
            mask |= 2;
        }
        if conn("east") {
            mask |= 4;
        }
        if conn("west") {
            mask |= 8;
        }
        if prop_val(props, "up").unwrap_or("true") == "true" || name.ends_with("_fence") {
            mask |= 16;
        }
        return BlockShape::WallOrFence { mask };
    }
    if name.ends_with("_pane") || name == "iron_bars" || name == "chain" {
        let mut mask = 0u8;
        if prop_val(props, "north") == Some("true") {
            mask |= 1;
        }
        if prop_val(props, "south") == Some("true") {
            mask |= 2;
        }
        if prop_val(props, "east") == Some("true") {
            mask |= 4;
        }
        if prop_val(props, "west") == Some("true") {
            mask |= 8;
        }
        return BlockShape::PaneOrBar { mask };
    }
    if name == "lantern"
        || name == "soul_lantern"
        || name.contains("candle")
        || name.contains("torch")
        || name.ends_with("_carpet")
        || name.ends_with("_sign")
        || name.ends_with("_button")
        || name.ends_with("_pressure_plate")
        || matches!(
            name,
            "poppy"
                | "dandelion"
                | "azure_bluet"
                | "cornflower"
                | "lily_of_the_valley"
                | "rose_bush"
                | "peony"
                | "lilac"
                | "sunflower"
                | "pink_petals"
                | "short_grass"
                | "tall_grass"
                | "fern"
                | "large_fern"
                | "amethyst_cluster"
        )
    {
        return BlockShape::SmallDeco;
    }
    BlockShape::FullCube
}

#[allow(clippy::type_complexity)]
fn classify_mc_material(
    name: &str,
    props: &[(&str, &str)],
    shape: BlockShape,
) -> (
    [f32; 3],
    f32,
    f32,
    [f32; 3],
    u16,
    u16,
    u16,
    bool,
    bool,
    f32,
    TexturePattern,
) {
    let full = shape == BlockShape::FullCube;

    // Water
    if name == "water" {
        return (
            [0.10, 0.42, 0.56],
            0.08,
            0.0,
            [0.0; 3],
            12,
            12,
            12,
            false,
            true,
            2.0,
            TexturePattern::WaterRipples,
        );
    }

    // Emissives
    if name == "glowstone" || name == "ochre_froglight" || name == "shroomlight" {
        return (
            [0.98, 0.78, 0.40],
            0.45,
            0.1,
            [5.2, 3.2, 1.1],
            14,
            14,
            14,
            full,
            false,
            6.0,
            TexturePattern::LanternLattice,
        );
    }
    if name == "sea_lantern" || name == "pearlescent_froglight" || name == "end_rod" {
        return (
            [0.62, 0.92, 0.98],
            0.22,
            0.1,
            [2.2, 4.4, 5.6],
            13,
            13,
            13,
            full,
            false,
            6.0,
            TexturePattern::CrystalFacets,
        );
    }
    if name == "verdant_froglight"
        || name == "lantern"
        || name == "torch"
        || name == "wall_torch"
        || name == "jack_o_lantern"
    {
        return (
            [0.96, 0.74, 0.34],
            0.40,
            0.2,
            [5.8, 3.4, 1.0],
            14,
            14,
            14,
            false,
            false,
            6.0,
            TexturePattern::LanternLattice,
        );
    }
    if name == "soul_lantern" || name == "soul_torch" {
        return (
            [0.34, 0.86, 0.96],
            0.40,
            0.2,
            [1.4, 4.4, 6.0],
            13,
            13,
            13,
            false,
            false,
            6.0,
            TexturePattern::CrystalFacets,
        );
    }
    if name == "magma_block" || name == "lava" {
        return (
            [0.88, 0.30, 0.08],
            0.65,
            0.0,
            [4.2, 1.2, 0.2],
            1,
            1,
            1,
            true,
            false,
            5.0,
            TexturePattern::StoneNoise,
        );
    }
    if name.contains("candle") && prop_val(props, "lit") != Some("false") {
        return (
            [0.95, 0.80, 0.48],
            0.50,
            0.0,
            [4.5, 2.8, 0.9],
            14,
            14,
            14,
            false,
            false,
            5.0,
            TexturePattern::LanternLattice,
        );
    }
    if name == "redstone_lamp" && prop_val(props, "lit") == Some("true") {
        return (
            [0.95, 0.68, 0.32],
            0.40,
            0.1,
            [5.0, 2.8, 0.9],
            14,
            14,
            14,
            true,
            false,
            6.0,
            TexturePattern::LanternLattice,
        );
    }

    // Glass & Ice
    if name.contains("stained_glass")
        || name == "glass"
        || name == "glass_pane"
        || name.contains("ice")
    {
        let c = tinted_color(name, [0.74, 0.90, 0.96]);
        return (
            c,
            0.10,
            0.05,
            [0.0; 3],
            11,
            11,
            11,
            false,
            false,
            1.6,
            TexturePattern::FrostedGlass,
        );
    }

    // Metals & Precious blocks
    if name.contains("gold") || name == "raw_gold_block" {
        return (
            [0.95, 0.76, 0.28],
            0.24,
            0.92,
            [0.0; 3],
            8,
            8,
            8,
            full,
            false,
            3.2,
            TexturePattern::GoldFiligree,
        );
    }
    if name.contains("iron_bars") {
        return (
            [0.52, 0.54, 0.58],
            0.36,
            0.85,
            [0.0; 3],
            9,
            9,
            9,
            false,
            false,
            1.5,
            TexturePattern::ObsidianGlass,
        );
    }
    if name.contains("iron") || name == "anvil" || name == "cauldron" {
        return (
            [0.74, 0.76, 0.78],
            0.32,
            0.88,
            [0.0; 3],
            3,
            3,
            3,
            full,
            false,
            2.2,
            TexturePattern::MarbleVeins,
        );
    }
    if name.contains("copper") {
        let c = if name.contains("oxidized") {
            [0.32, 0.62, 0.52]
        } else if name.contains("weathered") {
            [0.42, 0.60, 0.45]
        } else if name.contains("exposed") {
            [0.64, 0.48, 0.40]
        } else {
            [0.78, 0.44, 0.28]
        };
        return (
            c,
            0.35,
            0.82,
            [0.0; 3],
            8,
            8,
            8,
            full,
            false,
            2.4,
            TexturePattern::GoldFiligree,
        );
    }
    if name.contains("amethyst") {
        return (
            [0.62, 0.38, 0.78],
            0.22,
            0.15,
            [0.2, 0.05, 0.35],
            13,
            13,
            13,
            full,
            false,
            3.0,
            TexturePattern::CrystalFacets,
        );
    }
    if name.contains("emerald") {
        return (
            [0.18, 0.78, 0.40],
            0.20,
            0.20,
            [0.0; 3],
            13,
            13,
            13,
            full,
            false,
            3.0,
            TexturePattern::CrystalFacets,
        );
    }
    if name.contains("diamond") {
        return (
            [0.42, 0.88, 0.90],
            0.18,
            0.20,
            [0.0; 3],
            13,
            13,
            13,
            full,
            false,
            3.0,
            TexturePattern::CrystalFacets,
        );
    }
    if name.contains("lapis") {
        return (
            [0.18, 0.32, 0.68],
            0.42,
            0.10,
            [0.0; 3],
            3,
            3,
            3,
            full,
            false,
            2.4,
            TexturePattern::MarbleVeins,
        );
    }

    // Obsidian / Blackstone / Deepslate / Basalt
    if name.contains("crying_obsidian") {
        return (
            [0.18, 0.14, 0.28],
            0.32,
            0.2,
            [0.4, 0.1, 0.8],
            9,
            9,
            9,
            full,
            false,
            2.6,
            TexturePattern::ObsidianGlass,
        );
    }
    if name.contains("obsidian") {
        return (
            [0.13, 0.12, 0.18],
            0.35,
            0.22,
            [0.0; 3],
            9,
            9,
            9,
            full,
            false,
            2.5,
            TexturePattern::ObsidianGlass,
        );
    }
    if name.contains("blackstone")
        || name.contains("deepslate_tiles")
        || name.contains("deepslate_bricks")
    {
        return (
            [0.21, 0.23, 0.27],
            0.64,
            0.05,
            [0.0; 3],
            4,
            4,
            4,
            full,
            false,
            2.2,
            TexturePattern::SlateShingles,
        );
    }
    if name.contains("deepslate") || name.contains("basalt") {
        return (
            [0.28, 0.30, 0.34],
            0.82,
            0.0,
            [0.0; 3],
            1,
            1,
            1,
            full,
            false,
            1.3,
            TexturePattern::StoneNoise,
        );
    }

    // Ruby / Crimson / Red bricks / Nether bricks (Floor 100 Ruby Palace & dark roofs!)
    if name.contains("red_nether_brick") {
        return (
            [0.42, 0.14, 0.16],
            0.68,
            0.02,
            [0.0; 3],
            2,
            2,
            2,
            full,
            false,
            2.8,
            TexturePattern::BrickMortar,
        );
    }
    if name.contains("nether_brick") {
        return (
            [0.22, 0.14, 0.17],
            0.72,
            0.02,
            [0.0; 3],
            2,
            2,
            2,
            full,
            false,
            2.5,
            TexturePattern::BrickMortar,
        );
    }
    if name.contains("redstone_block") {
        return (
            [0.72, 0.12, 0.12],
            0.32,
            0.2,
            [0.45, 0.05, 0.05],
            3,
            3,
            3,
            full,
            false,
            3.2,
            TexturePattern::CrystalFacets,
        );
    }
    if name.contains("crimson") {
        return (
            [0.52, 0.18, 0.26],
            0.74,
            0.0,
            [0.0; 3],
            7,
            7,
            7,
            full,
            false,
            2.5,
            TexturePattern::WoodPlanks,
        );
    }
    if name.contains("warped") {
        return (
            [0.18, 0.52, 0.48],
            0.74,
            0.0,
            [0.0; 3],
            7,
            7,
            7,
            full,
            false,
            2.5,
            TexturePattern::WoodPlanks,
        );
    }
    if name == "bricks" || name.starts_with("brick_") {
        return (
            [0.58, 0.30, 0.24],
            0.82,
            0.0,
            [0.0; 3],
            2,
            2,
            2,
            full,
            false,
            2.0,
            TexturePattern::BrickMortar,
        );
    }

    // Quartz / Calcite / Marble / Diorite / Snow
    if name.contains("quartz") || name == "calcite" || name == "snow_block" || name == "snow" {
        return (
            [0.88, 0.87, 0.84],
            0.44,
            0.0,
            [0.0; 3],
            3,
            3,
            3,
            full,
            false,
            2.0,
            TexturePattern::MarbleVeins,
        );
    }
    if name.contains("diorite") {
        return (
            [0.76, 0.76, 0.75],
            0.72,
            0.0,
            [0.0; 3],
            1,
            1,
            1,
            full,
            false,
            1.4,
            TexturePattern::StoneNoise,
        );
    }
    if name.contains("prismarine") {
        return (
            [0.34, 0.62, 0.58],
            0.56,
            0.05,
            [0.0; 3],
            2,
            2,
            2,
            full,
            false,
            2.2,
            TexturePattern::BrickMortar,
        );
    }

    // Sandstone & Red Sandstone
    if name.contains("red_sandstone") {
        return (
            [0.74, 0.38, 0.18],
            0.82,
            0.0,
            [0.0; 3],
            2,
            2,
            2,
            full,
            false,
            2.0,
            TexturePattern::BrickMortar,
        );
    }
    if name.contains("sandstone") {
        return (
            [0.82, 0.75, 0.56],
            0.84,
            0.0,
            [0.0; 3],
            2,
            2,
            2,
            full,
            false,
            1.8,
            TexturePattern::BrickMortar,
        );
    }

    // Stone Bricks / Mud Bricks / Cobble / Andesite / Granite / Tuff / Stone
    if name.contains("mossy") {
        return (
            [0.42, 0.50, 0.38],
            0.88,
            0.0,
            [0.0; 3],
            10,
            10,
            1,
            full,
            false,
            1.4,
            TexturePattern::MossyStone,
        );
    }
    if name.contains("stone_brick") || name.contains("mud_brick") {
        return (
            [0.58, 0.57, 0.55],
            0.80,
            0.0,
            [0.0; 3],
            2,
            2,
            2,
            full,
            false,
            1.5,
            TexturePattern::BrickMortar,
        );
    }
    if name.contains("granite") {
        return (
            [0.62, 0.44, 0.38],
            0.78,
            0.0,
            [0.0; 3],
            1,
            1,
            1,
            full,
            false,
            1.3,
            TexturePattern::StoneNoise,
        );
    }
    if name.contains("andesite")
        || name.contains("cobble")
        || name == "tuff"
        || name == "stone"
        || name == "smooth_stone"
    {
        return (
            [0.49, 0.51, 0.54],
            0.86,
            0.0,
            [0.0; 3],
            1,
            1,
            1,
            full,
            false,
            1.0,
            TexturePattern::StoneNoise,
        );
    }

    // Concrete / Terracotta / Wool / Carpet
    if name.contains("concrete")
        || name.contains("terracotta")
        || name.contains("wool")
        || name.contains("carpet")
    {
        let base = if name.contains("terracotta") {
            [0.60, 0.38, 0.28]
        } else {
            [0.82, 0.82, 0.82]
        };
        let c = tinted_color(name, base);
        let pat = if name.contains("wool") || name.contains("carpet") {
            TexturePattern::FoliageLeaf
        } else {
            TexturePattern::MarbleVeins
        };
        return (c, 0.82, 0.0, [0.0; 3], 3, 3, 3, full, false, 2.0, pat);
    }

    // Wood / Planks / Logs / Bookshelf (guard leaves so spruce_leaves/birch_leaves hit foliage below!)
    let is_foliage = name.contains("leaves");
    if name.contains("dark_oak") && !is_foliage {
        return (
            [0.28, 0.19, 0.11],
            0.78,
            0.0,
            [0.0; 3],
            7,
            7,
            7,
            full,
            false,
            1.8,
            TexturePattern::WoodPlanks,
        );
    }
    if name.contains("spruce") && !is_foliage {
        return (
            [0.42, 0.29, 0.17],
            0.78,
            0.0,
            [0.0; 3],
            7,
            7,
            7,
            full,
            false,
            1.8,
            TexturePattern::WoodPlanks,
        );
    }
    if name.contains("birch") && !is_foliage {
        return (
            [0.76, 0.69, 0.50],
            0.76,
            0.0,
            [0.0; 3],
            7,
            7,
            7,
            full,
            false,
            1.8,
            TexturePattern::WoodPlanks,
        );
    }
    if name.contains("cherry") && !is_foliage {
        return (
            [0.82, 0.62, 0.60],
            0.74,
            0.0,
            [0.0; 3],
            7,
            7,
            7,
            full,
            false,
            2.0,
            TexturePattern::WoodPlanks,
        );
    }
    if name.contains("plank")
        || name.contains("log")
        || name.contains("wood")
        || name.contains("fence")
        || name.contains("stairs")
        || name.contains("slab")
        || name.contains("door")
        || name == "bookshelf"
    {
        return (
            [0.54, 0.38, 0.23],
            0.78,
            0.0,
            [0.0; 3],
            7,
            7,
            7,
            full,
            false,
            1.8,
            TexturePattern::WoodPlanks,
        );
    }

    // Foliage / Grass / Dirt / Nature
    if name == "grass_block" {
        return (
            [0.34, 0.58, 0.24],
            0.92,
            0.0,
            [0.0; 3],
            5,
            6,
            6,
            true,
            false,
            1.8,
            TexturePattern::GrassTop,
        );
    }
    if name == "moss_block" || name == "moss_carpet" {
        return (
            [0.34, 0.52, 0.22],
            0.92,
            0.0,
            [0.0; 3],
            5,
            5,
            5,
            full,
            false,
            1.8,
            TexturePattern::GrassTop,
        );
    }
    if name.contains("cherry_leaves") || name == "pink_petals" {
        return (
            [0.92, 0.62, 0.74],
            0.85,
            0.0,
            [0.0; 3],
            15,
            15,
            15,
            full,
            false,
            2.8,
            TexturePattern::FoliageLeaf,
        );
    }
    if name.contains("leaves")
        || name.contains("azalea")
        || name.contains("vine")
        || name.contains("grass")
        || name.contains("fern")
    {
        let c = if name.contains("spruce") {
            [0.20, 0.36, 0.22]
        } else if name.contains("birch") {
            [0.36, 0.54, 0.24]
        } else {
            [0.25, 0.50, 0.21]
        };
        return (
            c,
            0.88,
            0.0,
            [0.0; 3],
            15,
            15,
            15,
            full,
            false,
            2.5,
            TexturePattern::FoliageLeaf,
        );
    }
    if name.contains("dirt")
        || name == "mud"
        || name == "farmland"
        || name == "soul_sand"
        || name == "podzol"
    {
        return (
            [0.40, 0.29, 0.19],
            0.95,
            0.0,
            [0.0; 3],
            6,
            6,
            6,
            true,
            false,
            1.1,
            TexturePattern::DirtSpeckle,
        );
    }
    if matches!(name, "poppy" | "rose_bush" | "red_tulip") {
        return (
            [0.85, 0.18, 0.20],
            0.75,
            0.0,
            [0.0; 3],
            15,
            15,
            15,
            false,
            false,
            2.6,
            TexturePattern::FoliageLeaf,
        );
    }
    if matches!(name, "dandelion" | "sunflower") {
        return (
            [0.95, 0.82, 0.20],
            0.75,
            0.0,
            [0.0; 3],
            15,
            15,
            15,
            false,
            false,
            2.6,
            TexturePattern::FoliageLeaf,
        );
    }
    if matches!(name, "cornflower" | "blue_orchid") {
        return (
            [0.28, 0.50, 0.92],
            0.75,
            0.0,
            [0.0; 3],
            15,
            15,
            15,
            false,
            false,
            2.6,
            TexturePattern::FoliageLeaf,
        );
    }

    // Fallback textured stone
    (
        [0.55, 0.55, 0.56],
        0.82,
        0.0,
        [0.0; 3],
        1,
        1,
        1,
        full,
        false,
        1.2,
        TexturePattern::StoneNoise,
    )
}

fn tinted_color(name: &str, default: [f32; 3]) -> [f32; 3] {
    if name.contains("white") {
        [0.92, 0.92, 0.90]
    } else if name.contains("light_gray") {
        [0.64, 0.64, 0.64]
    } else if name.contains("gray") {
        [0.34, 0.35, 0.37]
    } else if name.contains("black") {
        [0.12, 0.12, 0.14]
    } else if name.contains("red") {
        [0.68, 0.20, 0.20]
    } else if name.contains("orange") {
        [0.85, 0.46, 0.16]
    } else if name.contains("yellow") {
        [0.88, 0.76, 0.22]
    } else if name.contains("lime") {
        [0.46, 0.78, 0.20]
    } else if name.contains("green") {
        [0.26, 0.48, 0.20]
    } else if name.contains("cyan") {
        [0.16, 0.56, 0.62]
    } else if name.contains("light_blue") {
        [0.42, 0.72, 0.90]
    } else if name.contains("blue") {
        [0.22, 0.32, 0.68]
    } else if name.contains("purple") {
        [0.48, 0.24, 0.66]
    } else if name.contains("magenta") {
        [0.74, 0.30, 0.68]
    } else if name.contains("pink") {
        [0.90, 0.58, 0.68]
    } else if name.contains("brown") {
        [0.44, 0.30, 0.20]
    } else {
        default
    }
}
