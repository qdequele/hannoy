use std::borrow::Cow;
use std::fmt;
use std::mem::size_of;

use bytemuck::{bytes_of, cast_slice, pod_read_unaligned};
use byteorder::{ByteOrder, NativeEndian};
use heed::{BoxedError, BytesDecode, BytesEncode};
use roaring::RoaringBitmap;

use crate::distance::Distance;
use crate::unaligned_vector::UnalignedVector;
use crate::ItemId;

#[derive(Clone, Debug)]
pub enum Node<'a, D: Distance> {
    Item(Item<'a, D>),
    Links(Links<'a>),
}

const NODE_TAG: u8 = 0;
/// Legacy links encoding: a serialized `RoaringBitmap`. Still decoded for
/// backward compatibility with databases written by previous versions, but
/// never written anymore.
const LINKS_TAG: u8 = 1;
/// Current links encoding: a flat, sorted, deduplicated array of native-endian
/// u32 ids, read zero-copy.
const FLAT_LINKS_TAG: u8 = 2;

impl<'a, D: Distance> Node<'a, D> {
    pub fn item(self) -> Option<Item<'a, D>> {
        if let Node::Item(item) = self {
            Some(item)
        } else {
            None
        }
    }

    pub fn links(self) -> Option<Links<'a>> {
        if let Node::Links(links) = self {
            Some(links)
        } else {
            None
        }
    }
}

/// An item node which corresponds to the vector inputed
/// by the user and the distance header.
pub struct Item<'a, D: Distance> {
    /// The header of this item.
    pub header: D::Header,
    /// The vector of this item.
    pub vector: Cow<'a, UnalignedVector<D::VectorCodec>>,
}

impl<D: Distance> fmt::Debug for Item<'_, D> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Item").field("header", &self.header).field("vector", &self.vector).finish()
    }
}

impl<D: Distance> Clone for Item<'_, D> {
    fn clone(&self) -> Self {
        Self { header: self.header, vector: self.vector.clone() }
    }
}

impl<D: Distance> Item<'_, D> {
    /// Converts the item into an owned version of itself by cloning
    /// the internal vector. Doing so will make it mutable.
    pub fn into_owned(self) -> Item<'static, D> {
        Item { header: self.header, vector: Cow::Owned(self.vector.into_owned()) }
    }

    /// Builds a new item from a `Vec<f32>`.
    pub fn new(vec: Vec<f32>) -> Self {
        let vector = UnalignedVector::from_vec(vec);
        let header = D::new_header(&vector);
        Self { header, vector }
    }
}

/// The neighbours of a node.
///
/// Two on-disk representations exist: the legacy serialized `RoaringBitmap`
/// and the current flat array of sorted u32 ids, which is read zero-copy.
#[derive(Clone)]
pub enum Links<'a> {
    /// Legacy on-disk representation, decoded for backward compatibility.
    Bitmap(Cow<'a, RoaringBitmap>),
    /// Current on-disk representation: sorted, deduplicated ids, zero-copy.
    Flat(ItemIds<'a>),
}

impl Default for Links<'_> {
    fn default() -> Self {
        Links::Flat(ItemIds::from_bytes(&[]))
    }
}

impl fmt::Debug for Links<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut list = f.debug_list();
        self.iter().for_each(|id| {
            list.entry(&id);
        });
        list.finish()
    }
}

impl<'a> Links<'a> {
    /// Iterates over the neighbour ids without allocating.
    pub fn iter(&self) -> LinksIter<'_> {
        match self {
            Links::Bitmap(bitmap) => LinksIter::Bitmap(bitmap.iter()),
            Links::Flat(ids) => LinksIter::Flat(ids.raw_bytes().chunks_exact(size_of::<ItemId>())),
        }
    }

    /// The number of neighbours.
    pub fn len(&self) -> u64 {
        match self {
            Links::Bitmap(bitmap) => bitmap.len(),
            Links::Flat(ids) => ids.len() as u64,
        }
    }

    /// Converts the links to an owned bitmap. Only meant for the cold paths
    /// performing set operations; the hot read paths use [`Self::iter`].
    pub fn to_bitmap(&self) -> RoaringBitmap {
        match self {
            Links::Bitmap(bitmap) => bitmap.as_ref().clone(),
            // ids are stored sorted and deduplicated
            Links::Flat(ids) => RoaringBitmap::from_sorted_iter(ids.iter())
                .unwrap_or_else(|_| RoaringBitmap::from_iter(ids.iter())),
        }
    }
}

/// A non-allocating iterator over the neighbour ids of a [`Links`] value.
pub enum LinksIter<'a> {
    /// Iterating a legacy bitmap.
    Bitmap(roaring::bitmap::Iter<'a>),
    /// Iterating a flat id array.
    Flat(std::slice::ChunksExact<'a, u8>),
}

impl Iterator for LinksIter<'_> {
    type Item = ItemId;

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            LinksIter::Bitmap(iter) => iter.next(),
            LinksIter::Flat(chunks) => chunks.next().map(NativeEndian::read_u32),
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            LinksIter::Bitmap(iter) => iter.size_hint(),
            LinksIter::Flat(chunks) => chunks.size_hint(),
        }
    }
}

#[derive(Clone)]
pub struct ItemIds<'a> {
    bytes: &'a [u8],
}

impl<'a> ItemIds<'a> {
    pub fn from_slice(slice: &[u32]) -> ItemIds<'_> {
        ItemIds::from_bytes(cast_slice(slice))
    }

    pub fn from_bytes(bytes: &[u8]) -> ItemIds<'_> {
        ItemIds { bytes }
    }

    pub fn raw_bytes(&self) -> &[u8] {
        self.bytes
    }

    pub fn len(&self) -> usize {
        self.bytes.len() / size_of::<ItemId>()
    }

    pub fn iter(&self) -> impl Iterator<Item = ItemId> + 'a {
        self.bytes.chunks_exact(size_of::<ItemId>()).map(NativeEndian::read_u32)
    }
}

impl fmt::Debug for ItemIds<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut list = f.debug_list();
        self.iter().for_each(|integer| {
            list.entry(&integer);
        });
        list.finish()
    }
}

/// The codec used internally to encode and decode nodes.
pub struct NodeCodec<D>(D);

impl<'a, D: Distance> BytesEncode<'a> for NodeCodec<D> {
    type EItem = Node<'a, D>;

    fn bytes_encode(item: &Self::EItem) -> Result<Cow<'a, [u8]>, BoxedError> {
        let mut bytes = Vec::new();
        match item {
            Node::Item(Item { header, vector }) => {
                bytes.push(NODE_TAG);
                bytes.extend_from_slice(bytes_of(header));
                bytes.extend(vector.as_bytes());
            }
            // The legacy encoding is kept for the backward-compatibility tests;
            // regular writes always go through the flat representation.
            Node::Links(Links::Bitmap(links)) => {
                bytes.push(LINKS_TAG);
                links.serialize_into(&mut bytes)?;
            }
            Node::Links(Links::Flat(ids)) => {
                bytes.push(FLAT_LINKS_TAG);
                bytes.extend_from_slice(ids.raw_bytes());
            }
        }
        Ok(Cow::Owned(bytes))
    }
}

impl<'a, D: Distance> BytesDecode<'a> for NodeCodec<D> {
    type DItem = Node<'a, D>;

    fn bytes_decode(bytes: &'a [u8]) -> Result<Self::DItem, BoxedError> {
        match bytes {
            [NODE_TAG, bytes @ ..] => {
                let (header_bytes, remaining) = bytes.split_at(size_of::<D::Header>());
                let header = pod_read_unaligned(header_bytes);
                let vector = UnalignedVector::<D::VectorCodec>::from_bytes(remaining)?;

                Ok(Node::Item(Item { header, vector }))
            }
            [LINKS_TAG, bytes @ ..] => {
                let links: Cow<'_, RoaringBitmap> =
                    Cow::Owned(RoaringBitmap::deserialize_from(bytes)?);
                Ok(Node::Links(Links::Bitmap(links)))
            }
            [FLAT_LINKS_TAG, bytes @ ..] => {
                Ok(Node::Links(Links::Flat(ItemIds::from_bytes(bytes))))
            }

            [unknown_tag, ..] => {
                Err(Box::new(InvalidNodeDecoding { unknown_tag: Some(*unknown_tag) }))
            }
            [] => Err(Box::new(InvalidNodeDecoding { unknown_tag: None })),
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub struct InvalidNodeDecoding {
    unknown_tag: Option<u8>,
}

impl fmt::Display for InvalidNodeDecoding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.unknown_tag {
            Some(unknown_tag) => write!(f, "Invalid node decoding: unknown tag {unknown_tag}"),
            None => write!(f, "Invalid node decoding: empty array of bytes"),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use heed::{BytesDecode, BytesEncode};
    use roaring::RoaringBitmap;

    use super::{Item, Links, Node, NodeCodec};
    use crate::distance::Cosine;
    use crate::internals::UnalignedVector;
    use crate::Distance;

    #[test]
    fn check_bytes_encode_decode() {
        type D = Cosine;

        let vector = UnalignedVector::from_vec(vec![1.0f32, 2.0f32]);
        let header = D::new_header(&vector);
        let item = Item { vector, header };
        let db_item = Node::Item(item);

        let bytes = NodeCodec::<D>::bytes_encode(&db_item);
        assert!(bytes.is_ok());
        let bytes = bytes.unwrap();
        dbg!("{}, {}", std::mem::size_of_val(&db_item), bytes.len());
        // dbg!("{:?}", &bytes);

        let db_item2 = NodeCodec::<D>::bytes_decode(bytes.as_ref());
        assert!(db_item2.is_ok());
        let db_item2 = db_item2.unwrap();

        dbg!("{:?}", &db_item2);
        dbg!("{:?}", &db_item);
    }

    #[test]
    fn test_codec() {
        type D = Cosine;

        let vector = UnalignedVector::from_vec(vec![1.0f32, 2.0f32]);
        let header = D::new_header(&vector);
        let item = Item { vector, header };
        let db_item = Node::Item(item.clone());

        let bytes = NodeCodec::<D>::bytes_encode(&db_item);
        assert!(bytes.is_ok());
        let bytes = bytes.unwrap();

        let new_item = NodeCodec::<D>::bytes_decode(bytes.as_ref());
        assert!(new_item.is_ok());
        let new_item = new_item.unwrap().item().unwrap();

        assert!(matches!(new_item.vector, Cow::Borrowed(_)));
        assert_eq!(new_item.vector.as_bytes(), item.vector.as_bytes());
    }

    #[test]
    fn test_flat_links_codec_roundtrip() {
        let ids = [1u32, 42, 1000, u32::MAX];
        let links = Links::Flat(super::ItemIds::from_slice(&ids));
        let db_item = Node::Links(links);
        let bytes = NodeCodec::<Cosine>::bytes_encode(&db_item).unwrap();

        let node = NodeCodec::<Cosine>::bytes_decode(&bytes).unwrap();
        let new_links = match node {
            Node::Links(links) => links,
            _ => unreachable!(),
        };
        // the current format must decode zero-copy
        assert!(matches!(new_links, Links::Flat(_)));
        assert_eq!(new_links.iter().collect::<Vec<_>>(), ids);
        assert_eq!(new_links.len(), ids.len() as u64);
        assert_eq!(new_links.to_bitmap(), RoaringBitmap::from_iter(ids));
    }

    // Databases written before the flat encoding store links as serialized
    // RoaringBitmaps under the legacy tag; they must remain readable.
    #[test]
    fn test_legacy_bitmap_links_still_decode() {
        let mut bitmap = RoaringBitmap::new();
        bitmap.insert(1);
        bitmap.insert(42);

        // encode through the legacy representation, exactly like old versions did
        let links = Links::Bitmap(Cow::Owned(bitmap.clone()));
        let db_item = Node::Links(links);
        let bytes = NodeCodec::<Cosine>::bytes_encode(&db_item).unwrap();
        // the legacy on-disk layout is `[LINKS_TAG, serialized roaring bitmap..]`
        assert_eq!(bytes[0], super::LINKS_TAG);
        let mut expected = vec![super::LINKS_TAG];
        bitmap.serialize_into(&mut expected).unwrap();
        assert_eq!(&*bytes, &expected);

        let node = NodeCodec::<Cosine>::bytes_decode(&bytes).unwrap();
        let new_links = match node {
            Node::Links(links) => links,
            _ => unreachable!(),
        };
        assert!(matches!(new_links, Links::Bitmap(_)));
        assert_eq!(new_links.iter().collect::<Vec<_>>(), vec![1, 42]);
        assert_eq!(new_links.to_bitmap(), bitmap);
    }
}
