//! 32^3 sparse voxel brick with O(1) uniform storage, bit-packed palette compression,
//! and LZ4 disk serialization.

use aetheris_core::{BRICK_SIZE, BRICK_VOLUME, BlockId};

#[derive(Clone, Debug)]
pub enum BrickStorage {
    Uniform(BlockId),
    Paletted {
        palette: Vec<BlockId>,
        bits_per_block: u8,
        words: Vec<u64>,
    },
}

/// A `32 x 32 x 32` voxel brick with revision tracking.
#[derive(Clone, Debug)]
pub struct Brick {
    pub storage: BrickStorage,
    pub revision: u64,
    pub dirty_mesh: bool,
}

impl Default for Brick {
    fn default() -> Self {
        Self::new_uniform(BlockId::AIR)
    }
}

impl Brick {
    #[inline]
    pub fn new_uniform(block: BlockId) -> Self {
        Self {
            storage: BrickStorage::Uniform(block),
            revision: 1,
            dirty_mesh: !block.is_air(),
        }
    }

    #[inline]
    pub const fn index(x: usize, y: usize, z: usize) -> usize {
        debug_assert!(x < BRICK_SIZE && y < BRICK_SIZE && z < BRICK_SIZE);
        x + BRICK_SIZE * z + (BRICK_SIZE * BRICK_SIZE) * y
    }

    #[inline]
    pub fn is_uniform_air(&self) -> bool {
        matches!(self.storage, BrickStorage::Uniform(BlockId::AIR))
    }

    /// Exact heap memory consumed by this brick's storage in bytes.
    pub fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + match &self.storage {
                BrickStorage::Uniform(_) => 0,
                BrickStorage::Paletted { palette, words, .. } => {
                    palette.capacity() * std::mem::size_of::<BlockId>()
                        + words.capacity() * std::mem::size_of::<u64>()
                }
            }
    }

    #[inline]
    pub fn get(&self, x: usize, y: usize, z: usize) -> BlockId {
        match &self.storage {
            BrickStorage::Uniform(b) => *b,
            BrickStorage::Paletted {
                palette,
                bits_per_block,
                words,
            } => {
                let idx = Self::index(x, y, z);
                let pal_idx = read_packed(words, *bits_per_block, idx);
                palette.get(pal_idx).copied().unwrap_or(BlockId::AIR)
            }
        }
    }

    pub fn set(&mut self, x: usize, y: usize, z: usize, block: BlockId) -> bool {
        let idx = Self::index(x, y, z);
        match &mut self.storage {
            BrickStorage::Uniform(existing) => {
                if *existing == block {
                    return false;
                }
                let old = *existing;
                let palette = vec![old, block];
                let bits = 1u8;
                let vals_per_word = 64 / bits as usize;
                let n_words = BRICK_VOLUME.div_ceil(vals_per_word);
                let mut words = vec![0u64; n_words];
                write_packed(&mut words, bits, idx, 1);
                self.storage = BrickStorage::Paletted {
                    palette,
                    bits_per_block: bits,
                    words,
                };
                self.revision += 1;
                self.dirty_mesh = true;
                true
            }
            BrickStorage::Paletted {
                palette,
                bits_per_block,
                words,
            } => {
                let cur_pal_idx = read_packed(words, *bits_per_block, idx);
                if palette.get(cur_pal_idx).copied() == Some(block) {
                    return false;
                }
                let pal_idx = if let Some(pos) = palette.iter().position(|&b| b == block) {
                    pos
                } else {
                    let pos = palette.len();
                    palette.push(block);
                    let needed_bits = bits_for_palette_len(palette.len());
                    if needed_bits > *bits_per_block {
                        *words = repack_words(words, *bits_per_block, needed_bits);
                        *bits_per_block = needed_bits;
                    }
                    pos
                };
                write_packed(words, *bits_per_block, idx, pal_idx as u64);
                self.revision += 1;
                self.dirty_mesh = true;
                true
            }
        }
    }

    /// Demote back to `Uniform` if all `32^3` voxels hold the identical block.
    pub fn compact(&mut self) {
        let BrickStorage::Paletted {
            palette,
            bits_per_block,
            words,
        } = &self.storage
        else {
            return;
        };
        if palette.is_empty() {
            self.storage = BrickStorage::Uniform(BlockId::AIR);
            return;
        }
        let first_idx = read_packed(words, *bits_per_block, 0);
        let first_block = palette[first_idx];
        for i in 1..BRICK_VOLUME {
            let pidx = read_packed(words, *bits_per_block, i);
            if palette[pidx] != first_block {
                return;
            }
        }
        self.storage = BrickStorage::Uniform(first_block);
    }

    /// Serialize this brick into an LZ4-compressed byte blob (for `.aeth` storage).
    pub fn compress_lz4(&self) -> Vec<u8> {
        let mut raw = Vec::new();
        match &self.storage {
            BrickStorage::Uniform(b) => {
                raw.push(0u8);
                raw.extend_from_slice(&b.0.to_le_bytes());
            }
            BrickStorage::Paletted {
                palette,
                bits_per_block,
                words,
            } => {
                raw.push(1u8);
                raw.push(*bits_per_block);
                raw.extend_from_slice(&(palette.len() as u16).to_le_bytes());
                for b in palette {
                    raw.extend_from_slice(&b.0.to_le_bytes());
                }
                raw.extend_from_slice(&(words.len() as u32).to_le_bytes());
                for &w in words {
                    raw.extend_from_slice(&w.to_le_bytes());
                }
            }
        }
        lz4_flex::compress_prepend_size(&raw)
    }

    /// Deserialize a brick from an LZ4-compressed byte blob.
    pub fn decompress_lz4(data: &[u8]) -> Result<Self, String> {
        // The size prefix is supplied by the archive, not by the allocator.
        const MAX_RAW: usize = 8 + 2 * u16::MAX as usize + 2 * BRICK_VOLUME;
        let (size, _) = lz4_flex::block::uncompressed_size(data).map_err(|e| e.to_string())?;
        if size > MAX_RAW {
            return Err("oversized brick payload".into());
        }
        let raw = lz4_flex::decompress_size_prepended(data)
            .map_err(|e| format!("lz4 decompress failed: {e}"))?;
        if raw.is_empty() {
            return Err("empty brick payload".into());
        }
        match raw[0] {
            0 => {
                if raw.len() < 3 {
                    return Err("truncated uniform brick".into());
                }
                let id = BlockId(u16::from_le_bytes([raw[1], raw[2]]));
                Ok(Self::new_uniform(id))
            }
            1 => {
                if raw.len() < 8 {
                    return Err("truncated paletted brick header".into());
                }
                let bits_per_block = raw[1];
                let pal_len = u16::from_le_bytes([raw[2], raw[3]]) as usize;
                if !matches!(bits_per_block, 1 | 2 | 4 | 8 | 16)
                    || pal_len == 0
                    || pal_len > (1 << bits_per_block)
                {
                    return Err("invalid brick palette layout".into());
                }
                let mut offset = 4;
                if raw.len() < offset + pal_len * 2 + 4 {
                    return Err("truncated paletted brick palette".into());
                }
                let mut palette = Vec::with_capacity(pal_len);
                for _ in 0..pal_len {
                    let id = BlockId(u16::from_le_bytes([raw[offset], raw[offset + 1]]));
                    palette.push(id);
                    offset += 2;
                }
                let word_len =
                    u32::from_le_bytes(raw[offset..offset + 4].try_into().unwrap()) as usize;
                offset += 4;
                if word_len != BRICK_VOLUME.div_ceil(64 / bits_per_block as usize)
                    || raw.len() != offset + word_len * 8
                {
                    return Err("invalid paletted brick word count".into());
                }
                let mut words = Vec::with_capacity(word_len);
                for _ in 0..word_len {
                    let w = u64::from_le_bytes(raw[offset..offset + 8].try_into().unwrap());
                    words.push(w);
                    offset += 8;
                }
                Ok(Self {
                    storage: BrickStorage::Paletted {
                        palette,
                        bits_per_block,
                        words,
                    },
                    revision: 1,
                    dirty_mesh: true,
                })
            }
            tag => Err(format!("unknown brick storage tag {tag}")),
        }
    }
}

#[inline]
const fn bits_for_palette_len(len: usize) -> u8 {
    if len <= 2 {
        1
    } else if len <= 4 {
        2
    } else if len <= 16 {
        4
    } else if len <= 256 {
        8
    } else {
        16
    }
}

#[inline]
fn read_packed(words: &[u64], bits: u8, idx: usize) -> usize {
    let vals_per_word = 64 / bits as usize;
    let word_idx = idx / vals_per_word;
    let bit_off = (idx % vals_per_word) * bits as usize;
    let mask = (1u64 << bits) - 1;
    ((words[word_idx] >> bit_off) & mask) as usize
}

#[inline]
fn write_packed(words: &mut [u64], bits: u8, idx: usize, val: u64) {
    let vals_per_word = 64 / bits as usize;
    let word_idx = idx / vals_per_word;
    let bit_off = (idx % vals_per_word) * bits as usize;
    let mask = (1u64 << bits) - 1;
    words[word_idx] = (words[word_idx] & !(mask << bit_off)) | ((val & mask) << bit_off);
}

fn repack_words(old_words: &[u64], old_bits: u8, new_bits: u8) -> Vec<u64> {
    let vals_per_word = 64 / new_bits as usize;
    let n_words = BRICK_VOLUME.div_ceil(vals_per_word);
    let mut new_words = vec![0u64; n_words];
    for i in 0..BRICK_VOLUME {
        let v = read_packed(old_words, old_bits, i) as u64;
        write_packed(&mut new_words, new_bits, i, v);
    }
    new_words
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_brick_layout_is_rejected_before_sampling() {
        for bits in [0, 1, 64] {
            let raw = [1, bits, 1, 0, 0, 0, 0, 0, 0, 0];
            assert!(Brick::decompress_lz4(&lz4_flex::compress_prepend_size(&raw)).is_err());
        }
        assert!(Brick::decompress_lz4(&u32::MAX.to_le_bytes()).is_err());
    }

    #[test]
    fn uniform_to_paletted_and_compact_roundtrip() {
        let mut brick = Brick::new_uniform(BlockId::AIR);
        assert!(brick.is_uniform_air());
        assert_eq!(brick.memory_bytes(), std::mem::size_of::<Brick>());

        for i in 0..20u16 {
            let x = (i as usize) % 32;
            let y = ((i as usize) * 3) % 32;
            let z = ((i as usize) * 7) % 32;
            brick.set(x, y, z, BlockId(i + 1));
        }
        for i in 0..20u16 {
            let x = (i as usize) % 32;
            let y = ((i as usize) * 3) % 32;
            let z = ((i as usize) * 7) % 32;
            assert_eq!(brick.get(x, y, z), BlockId(i + 1));
        }

        // LZ4 roundtrip
        let blob = brick.compress_lz4();
        let restored = Brick::decompress_lz4(&blob).unwrap();
        for i in 0..20u16 {
            let x = (i as usize) % 32;
            let y = ((i as usize) * 3) % 32;
            let z = ((i as usize) * 7) % 32;
            assert_eq!(restored.get(x, y, z), BlockId(i + 1));
        }

        // Reset back to air and compact to O(1)
        for i in 0..20u16 {
            let x = (i as usize) % 32;
            let y = ((i as usize) * 3) % 32;
            let z = ((i as usize) * 7) % 32;
            brick.set(x, y, z, BlockId::AIR);
        }
        brick.compact();
        assert!(brick.is_uniform_air());
    }
}
