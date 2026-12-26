//! Zero-dependency big-endian Java Edition NBT parser with gzip and zlib decompression.

use ahash::AHashMap;
use flate2::read::{GzDecoder, ZlibDecoder};
use std::io::Read;

const MAX_NBT_DEPTH: usize = 128;
const MAX_NBT_BYTES: usize = 128 * 1024 * 1024;
const MAX_NBT_TAGS: usize = 1_000_000;

/// NBT tag IDs (`TAG_End = 0 .. TAG_Long_Array = 12`).
const TAG_END: u8 = 0;
const TAG_BYTE: u8 = 1;
const TAG_SHORT: u8 = 2;
const TAG_INT: u8 = 3;
const TAG_LONG: u8 = 4;
const TAG_FLOAT: u8 = 5;
const TAG_DOUBLE: u8 = 6;
const TAG_BYTE_ARRAY: u8 = 7;
const TAG_STRING: u8 = 8;
const TAG_LIST: u8 = 9;
const TAG_COMPOUND: u8 = 10;
const TAG_INT_ARRAY: u8 = 11;
const TAG_LONG_ARRAY: u8 = 12;

/// Dynamic Java NBT value tree.
#[derive(Clone, Debug, PartialEq)]
pub enum NbtValue {
    Byte(i8),
    Short(i16),
    Int(i32),
    Long(i64),
    Float(f32),
    Double(f64),
    ByteArray(Vec<u8>),
    String(String),
    List(Vec<NbtValue>),
    Compound(AHashMap<String, NbtValue>),
    IntArray(Vec<i32>),
    LongArray(Vec<i64>),
}

impl NbtValue {
    #[inline]
    pub fn as_compound(&self) -> Option<&AHashMap<String, NbtValue>> {
        match self {
            Self::Compound(map) => Some(map),
            _ => None,
        }
    }

    #[inline]
    pub fn get(&self, key: &str) -> Option<&NbtValue> {
        self.as_compound()?.get(key)
    }

    #[inline]
    pub fn as_i8(&self) -> Option<i8> {
        match *self {
            Self::Byte(v) => Some(v),
            _ => None,
        }
    }

    #[inline]
    pub fn as_i32(&self) -> Option<i32> {
        match *self {
            Self::Byte(v) => Some(v as i32),
            Self::Short(v) => Some(v as i32),
            Self::Int(v) => Some(v),
            _ => None,
        }
    }

    #[inline]
    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Self::Byte(v) => Some(v as i64),
            Self::Short(v) => Some(v as i64),
            Self::Int(v) => Some(v as i64),
            Self::Long(v) => Some(v),
            _ => None,
        }
    }

    #[inline]
    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::Float(v) => Some(v),
            Self::Double(v) => Some(v as f32),
            _ => None,
        }
    }

    #[inline]
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::Float(v) => Some(v as f64),
            Self::Double(v) => Some(v),
            _ => None,
        }
    }

    #[inline]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    #[inline]
    pub fn as_list(&self) -> Option<&[NbtValue]> {
        match self {
            Self::List(items) => Some(items.as_slice()),
            _ => None,
        }
    }

    #[inline]
    pub fn as_byte_array(&self) -> Option<&[u8]> {
        match self {
            Self::ByteArray(bytes) => Some(bytes.as_slice()),
            _ => None,
        }
    }

    #[inline]
    pub fn as_int_array(&self) -> Option<&[i32]> {
        match self {
            Self::IntArray(vals) => Some(vals.as_slice()),
            _ => None,
        }
    }

    #[inline]
    pub fn as_long_array(&self) -> Option<&[i64]> {
        match self {
            Self::LongArray(vals) => Some(vals.as_slice()),
            _ => None,
        }
    }
}

/// Parse an uncompressed big-endian Java NBT stream, returning `(root_name, root_value)`.
pub fn parse_nbt(bytes: &[u8]) -> Result<(String, NbtValue), String> {
    if bytes.len() > MAX_NBT_BYTES {
        return Err("NBT exceeds 128 MiB".into());
    }
    let mut reader = Cursor::new(bytes);
    let root_tag = reader.read_u8()?;
    if root_tag == TAG_END {
        return Err("unexpected TAG_End at root".into());
    }
    let root_name = reader.read_string()?;
    let root_val = reader.read_payload(root_tag, 0)?;
    Ok((root_name, root_val))
}

/// Decompress gzip-encoded bytes and parse Java NBT.
pub fn parse_gzip_nbt(bytes: &[u8]) -> Result<(String, NbtValue), String> {
    parse_compressed(GzDecoder::new(bytes), MAX_NBT_BYTES)
}

/// Decompress zlib-encoded bytes and parse Java NBT.
pub fn parse_zlib_nbt(bytes: &[u8]) -> Result<(String, NbtValue), String> {
    parse_compressed(ZlibDecoder::new(bytes), MAX_NBT_BYTES)
}

fn parse_compressed(reader: impl Read, limit: usize) -> Result<(String, NbtValue), String> {
    let mut data = Vec::new();
    reader
        .take(limit as u64 + 1)
        .read_to_end(&mut data)
        .map_err(|e| format!("NBT decompression failed: {e}"))?;
    if data.len() > limit {
        return Err(format!("decompressed NBT exceeds {limit} bytes"));
    }
    parse_nbt(&data)
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
    tags_left: usize,
}

impl<'a> Cursor<'a> {
    #[inline]
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            tags_left: MAX_NBT_TAGS,
        }
    }

    #[inline]
    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    #[inline]
    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.remaining() < n {
            return Err(format!(
                "unexpected EOF at offset {} (needed {n} bytes, {} remaining)",
                self.pos,
                self.remaining()
            ));
        }
        let slice = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }

    #[inline]
    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.read_bytes(1)?[0])
    }

    #[inline]
    fn read_i8(&mut self) -> Result<i8, String> {
        Ok(self.read_u8()? as i8)
    }

    #[inline]
    fn read_u16(&mut self) -> Result<u16, String> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_be_bytes([b[0], b[1]]))
    }

    #[inline]
    fn read_i16(&mut self) -> Result<i16, String> {
        let b = self.read_bytes(2)?;
        Ok(i16::from_be_bytes([b[0], b[1]]))
    }

    #[inline]
    fn read_i32(&mut self) -> Result<i32, String> {
        let b = self.read_bytes(4)?;
        Ok(i32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[inline]
    fn read_i64(&mut self) -> Result<i64, String> {
        let b = self.read_bytes(8)?;
        Ok(i64::from_be_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    #[inline]
    fn read_f32(&mut self) -> Result<f32, String> {
        let b = self.read_bytes(4)?;
        Ok(f32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[inline]
    fn read_f64(&mut self) -> Result<f64, String> {
        let b = self.read_bytes(8)?;
        Ok(f64::from_be_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_len(&mut self, elem_size: usize, label: &str) -> Result<usize, String> {
        let raw = self.read_i32()?;
        if raw < 0 {
            return Err(format!("negative {label} length: {raw}"));
        }
        let len = raw as usize;
        let needed_bytes = len
            .checked_mul(elem_size)
            .ok_or_else(|| format!("{label} length overflow: {len}"))?;
        if needed_bytes > self.remaining() {
            return Err(format!(
                "{label} length {len} ({needed_bytes} bytes) exceeds remaining {} bytes",
                self.remaining()
            ));
        }
        Ok(len)
    }

    fn read_string(&mut self) -> Result<String, String> {
        let len = self.read_u16()? as usize;
        let bytes = self.read_bytes(len)?;
        match std::str::from_utf8(bytes) {
            Ok(s) => Ok(s.to_owned()),
            Err(_) => Ok(String::from_utf8_lossy(bytes).into_owned()),
        }
    }

    fn read_payload(&mut self, tag: u8, depth: usize) -> Result<NbtValue, String> {
        self.tags_left = self
            .tags_left
            .checked_sub(1)
            .ok_or("NBT tag budget exceeded")?;
        if depth > MAX_NBT_DEPTH {
            return Err("NBT recursion depth exceeded".into());
        }
        match tag {
            TAG_BYTE => Ok(NbtValue::Byte(self.read_i8()?)),
            TAG_SHORT => Ok(NbtValue::Short(self.read_i16()?)),
            TAG_INT => Ok(NbtValue::Int(self.read_i32()?)),
            TAG_LONG => Ok(NbtValue::Long(self.read_i64()?)),
            TAG_FLOAT => Ok(NbtValue::Float(self.read_f32()?)),
            TAG_DOUBLE => Ok(NbtValue::Double(self.read_f64()?)),
            TAG_BYTE_ARRAY => {
                let len = self.read_len(1, "TAG_Byte_Array")?;
                let slice = self.read_bytes(len)?;
                Ok(NbtValue::ByteArray(slice.to_vec()))
            }
            TAG_STRING => Ok(NbtValue::String(self.read_string()?)),
            TAG_LIST => {
                let elem_tag = self.read_u8()?;
                let raw_len = self.read_i32()?;
                if raw_len <= 0 {
                    return Ok(NbtValue::List(Vec::new()));
                }
                let len = raw_len as usize;
                if elem_tag == TAG_END {
                    return Err("non-empty TAG_List with TAG_End element type".into());
                }
                if len > self.remaining() {
                    return Err(format!(
                        "TAG_List length {len} exceeds remaining {} bytes",
                        self.remaining()
                    ));
                }
                if len > self.tags_left {
                    return Err("NBT tag budget exceeded".into());
                }
                let mut items = Vec::with_capacity(len.min(4096));
                for _ in 0..len {
                    items.push(self.read_payload(elem_tag, depth + 1)?);
                }
                Ok(NbtValue::List(items))
            }
            TAG_COMPOUND => {
                let mut map = AHashMap::new();
                loop {
                    let child_tag = self.read_u8()?;
                    if child_tag == TAG_END {
                        break;
                    }
                    let key = self.read_string()?;
                    let val = self.read_payload(child_tag, depth + 1)?;
                    map.insert(key, val);
                }
                Ok(NbtValue::Compound(map))
            }
            TAG_INT_ARRAY => {
                let len = self.read_len(4, "TAG_Int_Array")?;
                let mut vals = Vec::with_capacity(len);
                for _ in 0..len {
                    vals.push(self.read_i32()?);
                }
                Ok(NbtValue::IntArray(vals))
            }
            TAG_LONG_ARRAY => {
                let len = self.read_len(8, "TAG_Long_Array")?;
                let mut vals = Vec::with_capacity(len);
                for _ in 0..len {
                    vals.push(self.read_i64()?);
                }
                Ok(NbtValue::LongArray(vals))
            }
            other => Err(format!("unknown NBT tag id: {other}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::{GzEncoder, ZlibEncoder};
    use std::io::Write;

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u16).to_be_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn build_sample_nbt() -> Vec<u8> {
        let mut buf = Vec::new();
        // Root Compound "Level"
        buf.push(TAG_COMPOUND);
        push_str(&mut buf, "Level");

        // Byte "Y" = -35
        buf.push(TAG_BYTE);
        push_str(&mut buf, "Y");
        buf.push((-35i8) as u8);

        // Int "xPos" = -12
        buf.push(TAG_INT);
        push_str(&mut buf, "xPos");
        buf.extend_from_slice(&(-12i32).to_be_bytes());

        // Long "seed" = 9876543210123
        buf.push(TAG_LONG);
        push_str(&mut buf, "seed");
        buf.extend_from_slice(&(9_876_543_210_123i64).to_be_bytes());

        // String "Name" = "minecraft:stone_bricks"
        buf.push(TAG_STRING);
        push_str(&mut buf, "Name");
        push_str(&mut buf, "minecraft:stone_bricks");

        // List of Strings "tags"
        buf.push(TAG_LIST);
        push_str(&mut buf, "tags");
        buf.push(TAG_STRING);
        buf.extend_from_slice(&2i32.to_be_bytes());
        push_str(&mut buf, "alpha");
        push_str(&mut buf, "beta");

        // ByteArray "bytes"
        buf.push(TAG_BYTE_ARRAY);
        push_str(&mut buf, "bytes");
        buf.extend_from_slice(&3i32.to_be_bytes());
        buf.extend_from_slice(&[10, 20, 255]);

        // IntArray "ints"
        buf.push(TAG_INT_ARRAY);
        push_str(&mut buf, "ints");
        buf.extend_from_slice(&2i32.to_be_bytes());
        buf.extend_from_slice(&(-42i32).to_be_bytes());
        buf.extend_from_slice(&1337i32.to_be_bytes());

        // LongArray "longs"
        buf.push(TAG_LONG_ARRAY);
        push_str(&mut buf, "longs");
        buf.extend_from_slice(&2i32.to_be_bytes());
        buf.extend_from_slice(&(-1i64).to_be_bytes());
        buf.extend_from_slice(&(0x0123_4567_89AB_CDEF_i64).to_be_bytes());

        // End root compound
        buf.push(TAG_END);
        buf
    }

    #[test]
    fn parse_compound_list_arrays_strings() {
        let raw = build_sample_nbt();
        let (name, val) = parse_nbt(&raw).unwrap();
        assert_eq!(name, "Level");
        assert_eq!(val.get("Y").and_then(|v| v.as_i8()), Some(-35));
        assert_eq!(val.get("Y").and_then(|v| v.as_i32()), Some(-35));
        assert_eq!(val.get("xPos").and_then(|v| v.as_i32()), Some(-12));
        assert_eq!(
            val.get("seed").and_then(|v| v.as_i64()),
            Some(9_876_543_210_123)
        );
        assert_eq!(
            val.get("Name").and_then(|v| v.as_str()),
            Some("minecraft:stone_bricks")
        );

        let list = val.get("tags").and_then(|v| v.as_list()).unwrap();
        assert_eq!(list.len(), 2);
        assert_eq!(list[0].as_str(), Some("alpha"));
        assert_eq!(list[1].as_str(), Some("beta"));

        assert_eq!(
            val.get("bytes").and_then(|v| v.as_byte_array()),
            Some(&[10u8, 20, 255][..])
        );
        assert_eq!(
            val.get("ints").and_then(|v| v.as_int_array()),
            Some(&[-42i32, 1337][..])
        );
        assert_eq!(
            val.get("longs").and_then(|v| v.as_long_array()),
            Some(&[-1i64, 0x0123_4567_89AB_CDEF][..])
        );
    }

    #[test]
    fn decoded_bytes_and_tag_counts_are_bounded() {
        let data = [TAG_COMPOUND, 0, 0, TAG_END];
        assert!(parse_compressed(&data[..], 4).is_ok());
        assert!(parse_compressed(&data[..], 3).is_err());
        let mut list = Cursor::new(&[TAG_BYTE, 0, 0, 0, 2, 1, 2]);
        list.tags_left = 2;
        assert!(list.read_payload(TAG_LIST, 0).is_err());
    }

    #[test]
    fn parse_gzip_and_zlib_roundtrip() {
        let raw = build_sample_nbt();

        let mut gz = GzEncoder::new(Vec::new(), Compression::fast());
        gz.write_all(&raw).unwrap();
        let gz_bytes = gz.finish().unwrap();
        let (name_gz, val_gz) = parse_gzip_nbt(&gz_bytes).unwrap();
        assert_eq!(name_gz, "Level");
        assert_eq!(
            val_gz.get("Name").and_then(|v| v.as_str()),
            Some("minecraft:stone_bricks")
        );

        let mut zl = ZlibEncoder::new(Vec::new(), Compression::fast());
        zl.write_all(&raw).unwrap();
        let zl_bytes = zl.finish().unwrap();
        let (name_zl, val_zl) = parse_zlib_nbt(&zl_bytes).unwrap();
        assert_eq!(name_zl, "Level");
        assert_eq!(val_zl.get("xPos").and_then(|v| v.as_i32()), Some(-12));
    }
}
