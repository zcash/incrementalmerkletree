//! Helpers for working with trees that support pruning unneeded leaves and branches.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;

use bitflags::bitflags;
use incrementalmerkletree::Marking;
use incrementalmerkletree::{
    frontier::NonEmptyFrontier, Address, Hashable, Level, Position, Retention,
};
use tracing::{trace, warn};

use crate::deferred::{DeferredHash, DeferredHashes, DeferredTree};
use crate::error::{InsertionError, QueryError};
use crate::{LocatedTree, Node, Tree};

bitflags! {
    /// Flags storing the [`Retention`] state of a leaf.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct RetentionFlags: u8 {
        /// An leaf with `EPHEMERAL` retention can be pruned as soon as we are certain that it is not part
        /// of the witness for a leaf with [`CHECKPOINT`] or [`MARKED`] retention.
        ///
        /// [`CHECKPOINT`]: RetentionFlags::CHECKPOINT
        /// [`MARKED`]: RetentionFlags::MARKED
        const EPHEMERAL = 0b00000000;

        /// A leaf with `CHECKPOINT` retention can be pruned when there are more than `max_checkpoints`
        /// additional checkpoint leaves, if it is not also a marked leaf.
        const CHECKPOINT = 0b00000001;

        /// A leaf with `MARKED` retention can be pruned only as a consequence of an explicit deletion
        /// action.
        const MARKED = 0b00000010;

        /// A leaf with `REFERENCE` retention will not be considered prunable until the `REFERENCE`
        /// flag is removed from the leaf. The `REFERENCE` flag will be removed at any point that
        /// the leaf is overwritten without `REFERENCE` retention, and `REFERENCE` retention cannot
        /// be added to an existing leaf.
        const REFERENCE = 0b00000100;
    }
}

impl RetentionFlags {
    pub fn is_checkpoint(&self) -> bool {
        (*self & RetentionFlags::CHECKPOINT) == RetentionFlags::CHECKPOINT
    }

    pub fn is_marked(&self) -> bool {
        (*self & RetentionFlags::MARKED) == RetentionFlags::MARKED
    }
}

impl fmt::Display for RetentionFlags {
    /// Renders the set retention flags as a `|`-separated list (`CHECKPOINT`, `MARKED`,
    /// `REFERENCE`), or `EPHEMERAL` when no flags are set.
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let mut parts = Vec::new();
        if self.contains(RetentionFlags::CHECKPOINT) {
            parts.push("CHECKPOINT");
        }
        if self.contains(RetentionFlags::MARKED) {
            parts.push("MARKED");
        }
        if self.contains(RetentionFlags::REFERENCE) {
            parts.push("REFERENCE");
        }
        if parts.is_empty() {
            f.write_str("EPHEMERAL")
        } else {
            f.write_str(&parts.join("|"))
        }
    }
}

impl<'a, C> From<&'a Retention<C>> for RetentionFlags {
    fn from(retention: &'a Retention<C>) -> Self {
        match retention {
            Retention::Ephemeral => RetentionFlags::EPHEMERAL,
            Retention::Checkpoint {
                marking: Marking::Marked,
                ..
            } => RetentionFlags::CHECKPOINT | RetentionFlags::MARKED,
            Retention::Checkpoint {
                marking: Marking::Reference,
                ..
            } => RetentionFlags::CHECKPOINT | RetentionFlags::REFERENCE,
            Retention::Checkpoint { .. } => RetentionFlags::CHECKPOINT,
            Retention::Marked => RetentionFlags::MARKED,
            Retention::Reference => RetentionFlags::REFERENCE,
        }
    }
}

impl<C> From<Retention<C>> for RetentionFlags {
    fn from(retention: Retention<C>) -> Self {
        RetentionFlags::from(&retention)
    }
}

/// A [`Tree`] specialized for Merkle storage with pruning support.
///
/// This is the concrete [`Tree`] used throughout `shardtree`. It pins the two
/// generic parameters of [`Tree`] to:
///
/// - Parent annotation `Option<Arc<H>>`: an optional cached Merkle hash for the
///   subtree rooted at that `Parent`. `None` means the hash is not stored and
///   must be recomputed from the children; `Some(h)` is a cached hash.
/// - Leaf value `(H, RetentionFlags)`: the leaf's Merkle hash paired with its
///   [`RetentionFlags`].
///
/// The "prunable" in the name comes from those [`RetentionFlags`]: each leaf
/// records whether it may be discarded (pruned) or must be retained. An
/// [`EPHEMERAL`](RetentionFlags::EPHEMERAL) leaf may be dropped once it is no
/// longer needed as part of a witness, whereas
/// [`CHECKPOINT`](RetentionFlags::CHECKPOINT),
/// [`MARKED`](RetentionFlags::MARKED), and
/// [`REFERENCE`](RetentionFlags::REFERENCE) leaves are retained under the
/// conditions documented on [`RetentionFlags`]. Pruning (see
/// [`PrunableTree::prune`]) collapses retained-hash-only structure into a
/// single annotated node, which is how the tree stays compact.
pub type PrunableTree<H> = Tree<Option<Arc<H>>, (H, RetentionFlags)>;

/// Errors that can occur when merging trees.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MergeError {
    Conflict(Address),
    TreeMalformed(Address),
}

impl From<MergeError> for InsertionError {
    fn from(value: MergeError) -> Self {
        match value {
            MergeError::Conflict(addr) => InsertionError::Conflict(addr),
            MergeError::TreeMalformed(addr) => InsertionError::InputMalformed(addr),
        }
    }
}

impl fmt::Display for MergeError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match &self {
            MergeError::Conflict(addr) => write!(
                f,
                "Inserted root conflicts with existing root at address {addr:?}"
            ),
            MergeError::TreeMalformed(addr) => {
                write!(f, "Merge input malformed at address {addr:?}")
            }
        }
    }
}

impl<H> PrunableTree<H>
where
    H: Hashable + Clone + PartialEq,
{
    /// Returns the the value if this is a leaf.
    pub fn leaf_value(&self) -> Option<&H> {
        self.0.leaf_value().map(|(h, _)| h)
    }

    /// Returns the cached root value with which the tree has been annotated for this node if it is
    /// available, otherwise return the value if this is a leaf.
    pub fn node_value(&self) -> Option<&H> {
        self.0.annotation().map_or_else(
            || self.leaf_value(),
            |rc_opt| rc_opt.as_ref().map(|rc| rc.as_ref()),
        )
    }

    /// Returns whether or not this tree is a leaf with `Marked` retention.
    pub fn is_marked_leaf(&self) -> bool {
        self.0
            .leaf_value()
            .is_some_and(|(_, retention)| retention.is_marked())
    }

    /// Returns `true` if it is possible to compute or retrieve the Merkle root of this
    /// tree.
    pub fn has_computable_root(&self) -> bool {
        match &self.0 {
            Node::Parent { ann, left, right } => {
                ann.is_some()
                    || (left.as_ref().has_computable_root() && right.as_ref().has_computable_root())
            }
            Node::Leaf { .. } => true,
            Node::Nil => false,
        }
    }

    /// Returns `true` if no additional leaves can be appended to the right hand side of this tree
    /// without over-filling it given its current depth.
    pub fn is_full(&self) -> bool {
        match &self.0 {
            Node::Nil => false,
            Node::Leaf { .. } => true,
            Node::Parent { ann, right, .. } => ann.is_some() || right.is_full(),
        }
    }

    /// Determines whether a tree has any [`Retention::Marked`] nodes.
    pub fn contains_marked(&self) -> bool {
        match &self.0 {
            Node::Parent { left, right, .. } => left.contains_marked() || right.contains_marked(),
            Node::Leaf { value: (_, r) } => r.is_marked(),
            Node::Nil => false,
        }
    }

    /// Returns the Merkle root of this tree, given the address of the root node, or
    /// a vector of the addresses of `Nil` nodes that inhibited the computation of
    /// such a root.
    ///
    /// # Parameters:
    /// * `truncate_at` An inclusive lower bound on positions in the tree beyond which all leaf
    ///   values will be treated as `Nil`.
    pub fn root_hash(&self, root_addr: Address, truncate_at: Position) -> Result<H, Vec<Address>> {
        if truncate_at <= root_addr.position_range_start() {
            // we are in the part of the tree where we're generating empty roots,
            // so no need to inspect the tree
            Ok(H::empty_root(root_addr.level()))
        } else {
            match &self.0 {
                Node::Parent { ann, left, right } => ann
                    .as_ref()
                    .filter(|_| truncate_at >= root_addr.position_range_end())
                    .map_or_else(
                        || {
                            // Compute the roots of the left and right children and hash them
                            // together.
                            let (l_addr, r_addr) = root_addr
                                .children()
                                .expect("The root address of a parent node must have children.");
                            accumulate_result_with(
                                left.root_hash(l_addr, truncate_at),
                                right.root_hash(r_addr, truncate_at),
                                |left_root, right_root| {
                                    H::combine(l_addr.level(), &left_root, &right_root)
                                },
                            )
                        },
                        |rc| {
                            // Since we have an annotation on the root, and we are not truncating
                            // within this subtree, we can just use the cached value.
                            Ok(rc.as_ref().clone())
                        },
                    ),
                Node::Leaf { value } => {
                    if truncate_at >= root_addr.position_range_end() {
                        // no truncation of this leaf is necessary, just use it
                        Ok(value.0.clone())
                    } else {
                        // we have a leaf value that is a subtree root created by hashing together
                        // the roots of child subtrees, but truncation would require that that leaf
                        // value be "split" into its constituent parts, which we can't do so we
                        // return an error
                        Err(vec![root_addr])
                    }
                }
                Node::Nil => Err(vec![root_addr]),
            }
        }
    }

    /// Returns a vector of the positions of [`Node::Leaf`] values in the tree having
    /// [`MARKED`](RetentionFlags::MARKED) retention.
    ///
    /// Computing the set of marked positions requires a full traversal of the tree, and so should
    /// be considered to be a somewhat expensive operation.
    pub fn marked_positions(&self, root_addr: Address) -> BTreeSet<Position> {
        match &self.0 {
            Node::Parent { left, right, .. } => {
                // We should never construct parent nodes where both children are Nil.
                // While we could handle that here, if we encountered that case it would
                // be indicative of a programming error elsewhere and so we assert instead.
                assert!(!(left.0.is_nil() && right.0.is_nil()));
                let (left_root, right_root) = root_addr
                    .children()
                    .expect("A parent node cannot appear at level 0");

                let mut left_incomplete = left.marked_positions(left_root);
                let mut right_incomplete = right.marked_positions(right_root);
                left_incomplete.append(&mut right_incomplete);
                left_incomplete
            }
            Node::Leaf {
                value: (_, retention),
            } => {
                let mut result = BTreeSet::new();
                if root_addr.level() == 0.into() && retention.is_marked() {
                    result.insert(Position::from(root_addr.index()));
                }
                result
            }
            Node::Nil => BTreeSet::new(),
        }
    }

    /// Prunes the tree: merges each pair of sibling leaves that does not have to be retained
    /// into one leaf.
    ///
    /// Two sibling leaves are merged when the left leaf is ephemeral and the right leaf is
    /// neither marked nor a reference. The merged leaf holds the hash of the two leaves and the
    /// retention flags of the right leaf. A merged leaf can then be merged with its own sibling.
    ///
    /// - Preconditions: `level` is the level of the root node of this tree. A parent node is
    ///   at level 1 or above.
    /// - Inputs: `level` is the level of the root node of this tree.
    /// - Outputs: the pruned tree. It has the same root as this tree.
    /// - Side effects: calls [`Hashable::combine`] once for each pair of leaves that it merges.
    ///   Panics if a parent node is at level 0.
    pub fn prune(self, level: Level) -> Self {
        match self {
            Tree(Node::Parent { ann, left, right }) => {
                // `Tree::unite` takes the level of the two children.
                let child_level = level - 1;
                Tree::unite(
                    child_level,
                    ann,
                    left.as_ref().clone().prune(child_level),
                    right.as_ref().clone().prune(child_level),
                )
            }
            other => other,
        }
    }

    /// Merges two trees that have the same root address.
    ///
    /// - Preconditions: `root_addr` is the address of the root of `self` and of `other`.
    /// - Inputs: the two trees to merge. Each holds a part of the nodes at and below
    ///   `root_addr`.
    /// - Outputs: a tree that holds the nodes of both trees. A leaf node that both trees hold
    ///   keeps the retention flags of both. If the two trees conflict, the result is
    ///   `MergeError::Conflict` with the address of the node at which they conflict.
    /// - Side effects: none.
    ///
    /// The two trees conflict at a node if one of these comparisons fails there:
    ///
    /// - Two leaf nodes must hold the same value.
    /// - A leaf node must hold the root of a parent node, if that root can be computed. The root
    ///   of a parent node that stores its root (a cached annotation) is the stored root.
    /// - The stored roots of two parent nodes must be equal.
    /// - The stored root of a parent node that both trees hold must be the root of the merged
    ///   children of that node, if the roots of both merged children can be computed.
    ///
    /// The merge compares the children of a node before it compares a stored root of that node
    /// with their root, and the left child before the right child. The error is for the first
    /// comparison that fails.
    ///
    /// The merge does not compare the roots of two parent nodes that store no root, because the
    /// comparisons below those nodes fail if the roots differ. The merge hashes only to compare
    /// a stored value with a root, and to join two leaf nodes that need not be kept apart.
    ///
    /// A stored root is not compared with the children below it in these cases, so a stored
    /// root that differs from the root of its children is not detected there:
    ///
    /// - The roots of the merged children cannot both be computed.
    /// - Only one of the two trees holds the node.
    /// - The other tree holds a leaf node at that address. The leaf is compared with the stored
    ///   root.
    ///
    /// The insertion and merge operations of this crate do not store a root that differs from
    /// the root of complete children. A tree constructed directly (for example with
    /// [`Tree::parent`]) or read from a [`ShardStore`](crate::store::ShardStore) written by other
    /// code can hold one.
    #[tracing::instrument()]
    pub fn merge_checked(self, root_addr: Address, other: Self) -> Result<Self, MergeError> {
        /// Pre-condition: `root_addr` must be the address of `t0` and `t1`.
        #[allow(clippy::type_complexity)]
        fn go<H>(
            addr: Address,
            t0: PrunableTree<H>,
            t1: PrunableTree<H>,
        ) -> Result<PrunableTree<H>, MergeError>
        where
            H: Hashable + Clone + PartialEq,
        {
            // Require that any roots the we compute will not be default-filled by picking
            // a starting valid fill point that is outside the range of leaf positions.
            let no_default_fill = addr.position_range_end();
            match (t0, t1) {
                (Tree(Node::Nil), other) | (other, Tree(Node::Nil)) => Ok(other),
                (Tree(Node::Leaf { value: vl }), Tree(Node::Leaf { value: vr })) => {
                    if vl.0 == vr.0 {
                        // Merge the flags together.
                        Ok(Tree::leaf((vl.0, vl.1 | vr.1)))
                    } else {
                        trace!(left = ?vl.0, right = ?vr.0, "Merge conflict for leaves");
                        Err(MergeError::Conflict(addr))
                    }
                }
                (Tree(Node::Leaf { value }), parent @ Tree(Node::Parent { .. }))
                | (parent @ Tree(Node::Parent { .. }), Tree(Node::Leaf { value })) => {
                    // The leaf is compared with the root of the parent only if that root can
                    // be computed. `root_hash` hashes the complete parts of a tree before it
                    // finds that the tree is incomplete, so do not call it in that case.
                    let parent_hash = parent
                        .has_computable_root()
                        .then(|| parent.root_hash(addr, no_default_fill).ok())
                        .flatten();
                    if parent_hash.iter().all(|r| r == &value.0) {
                        Ok(parent.reannotate_root(Some(Arc::new(value.0))))
                    } else {
                        trace!(leaf = ?value, node = ?parent_hash, "Merge conflict for leaf into node");
                        Err(MergeError::Conflict(addr))
                    }
                }
                (
                    Tree(Node::Parent {
                        ann: lann,
                        left: ll,
                        right: lr,
                    }),
                    Tree(Node::Parent {
                        ann: rann,
                        left: rl,
                        right: rr,
                    }),
                ) => {
                    // The roots of the two parents are not computed and compared here. If
                    // neither parent stores a root, the roots differ only if a comparison
                    // below this node fails.
                    if lann.iter().zip(&rann).any(|(l, r)| l != r) {
                        trace!(left = ?lann, right = ?rann, "Merge conflict for stored roots");
                        Err(MergeError::Conflict(addr))
                    } else {
                        let (l_addr, r_addr) =
                            addr.children().ok_or(MergeError::TreeMalformed(addr))?;
                        let ann = lann.or(rann);
                        let new_left = go(l_addr, ll.as_ref().clone(), rl.as_ref().clone())?;
                        let new_right = go(r_addr, lr.as_ref().clone(), rr.as_ref().clone())?;
                        // A stored root is compared with the root of the merged children
                        // whenever that root can be computed, also when one input already had
                        // complete children. This detects a stored root that does not match
                        // the children stored below it.
                        PrunableTree::check_annotation(addr, &ann, &new_left, &new_right)?;
                        Ok(Tree::unite(addr.level() - 1, ann, new_left, new_right))
                    }
                }
            }
        }

        go(root_addr, self, other)
    }

    /// Checks a parent's cached root annotation against the root of its children.
    ///
    /// Returns [`MergeError::Conflict`] if `ann` is present, the roots of both `left` and `right`
    /// can be computed, and the root of the two children differs from `ann`. An annotation over
    /// children whose roots cannot yet be computed is not checked; the caller must check it when
    /// the children become complete.
    ///
    /// `addr` must be the address of the parent of `left` and `right`.
    fn check_annotation(
        addr: Address,
        ann: &Option<Arc<H>>,
        left: &Self,
        right: &Self,
    ) -> Result<(), MergeError> {
        match ann {
            Some(claimed) if left.has_computable_root() && right.has_computable_root() => {
                let (l_addr, r_addr) = addr.children().ok_or(MergeError::TreeMalformed(addr))?;
                let computed = accumulate_result_with(
                    left.root_hash(l_addr, l_addr.position_range_end()),
                    right.root_hash(r_addr, r_addr.position_range_end()),
                    |l, r| H::combine(l_addr.level(), &l, &r),
                )
                .map_err(|_| MergeError::TreeMalformed(addr))?;
                if &computed == claimed.as_ref() {
                    Ok(())
                } else {
                    trace!(ann = ?claimed, computed = ?computed, "Annotation conflicts with children");
                    Err(MergeError::Conflict(addr))
                }
            }
            _ => Ok(()),
        }
    }

    /// Unite two nodes by either constructing a new parent node, or, if both nodes are ephemeral
    /// leaves or Nil, constructing a replacement parent by hashing leaf values together (or a
    /// replacement `Nil` value).
    ///
    /// `level` must be the level of the two nodes that are being joined.
    pub(crate) fn unite(level: Level, ann: Option<Arc<H>>, left: Self, right: Self) -> Self {
        if ann.is_none() && left.is_nil() && right.is_nil() {
            return Tree::empty();
        }
        match Self::mergeable_leaves(&left, &right) {
            Some((left_hash, right_hash, flags)) => {
                Tree::leaf((H::combine(level, left_hash, right_hash), flags))
            }
            None => Tree::parent(ann, left, right),
        }
    }

    /// Returns the hashes of two sibling leaves that [`Self::unite`] replaces with one leaf, and
    /// the retention flags of that leaf.
    ///
    /// - Preconditions: `left` and `right` are siblings.
    /// - Inputs: `left` is the left sibling, and `right` is the right sibling.
    /// - Outputs: `None` if either node is not a leaf, or if [`merged_leaf_flags`] returns
    ///   `None` for the flags of the two leaves. Otherwise the hash of `left`, the hash of
    ///   `right`, and the flags of the replacement leaf.
    /// - Side effects: none.
    pub(crate) fn mergeable_leaves<'a>(
        left: &'a Self,
        right: &'a Self,
    ) -> Option<(&'a H, &'a H, RetentionFlags)> {
        match (&left.0, &right.0) {
            (
                Node::Leaf {
                    value: (left_hash, left_flags),
                },
                Node::Leaf {
                    value: (right_hash, right_flags),
                },
            ) => merged_leaf_flags(*left_flags, *right_flags)
                .map(|flags| (left_hash, right_hash, flags)),
            _ => None,
        }
    }
}

/// Returns the retention flags of the leaf that replaces two sibling leaves, if one leaf can
/// replace them.
///
/// - Preconditions: none.
/// - Inputs: `left` holds the flags of the left leaf, and `right` holds the flags of the right
///   leaf.
/// - Outputs: `None` if `left` has a flag, or if `right` is marked or is a reference. In those
///   cases both leaves must be kept. Otherwise the flags of `right`. The replacement leaf has
///   the flags of `right`, so it keeps a checkpoint at the last position of the right leaf.
/// - Side effects: none.
pub(crate) fn merged_leaf_flags(
    left: RetentionFlags,
    right: RetentionFlags,
) -> Option<RetentionFlags> {
    (left == RetentionFlags::EPHEMERAL
        && (right & (RetentionFlags::MARKED | RetentionFlags::REFERENCE))
            == RetentionFlags::EPHEMERAL)
        .then_some(right)
}

/// A [`PrunableTree`] paired with the [`Address`] of its root.
///
/// See [`PrunableTree`] for the meaning of the annotation and leaf types and of
/// "prunable", and [`LocatedTree`] for what pairing a tree with its (absolute)
/// address adds.
pub type LocatedPrunableTree<H> = LocatedTree<Option<Arc<H>>, (H, RetentionFlags)>;

impl<H: fmt::Display> LocatedPrunableTree<H> {
    /// Returns a multi-line, indented "connector" rendering of this tree (top-down, root first), in
    /// the style of the `tree` command using ASCII connectors `|-- ` and `` `-- ``.
    ///
    /// This is a convenience wrapper around [`LocatedTree::pretty_print_indented_with`] that renders
    /// the annotation and leaf-value types of a prunable tree: missing parent annotations as `-`,
    /// and leaf values with their retention flags.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    /// use incrementalmerkletree::{Address, Level};
    /// use shardtree::{LocatedTree, Node, Tree, RetentionFlags};
    ///
    /// let tree = LocatedTree::from_parts(
    ///     Address::from_parts(Level::from(1), 0),
    ///     Tree::parent(
    ///         None,
    ///         Tree::leaf(("a".to_string(), RetentionFlags::EPHEMERAL)),
    ///         Tree::leaf(("b".to_string(), RetentionFlags::MARKED)),
    ///     ),
    /// )
    /// .unwrap();
    ///
    /// assert_eq!(
    ///     tree.pretty_print_indented(),
    ///     "[1,0] Parent (ann: -)\n|-- [0,0] Leaf a (EPHEMERAL)\n`-- [0,1] Leaf b (MARKED)",
    /// );
    /// ```
    pub fn pretty_print_indented(&self) -> String {
        self.pretty_print_indented_with(
            |ann: &Option<Arc<H>>| {
                ann.as_ref()
                    .map_or_else(|| "-".to_string(), |h| h.to_string())
            },
            |value: &(H, RetentionFlags)| format!("{} ({})", value.0, value.1),
        )
    }

    /// Returns a 2D, "inverted tree" rendering of this tree: terminal nodes on top, diagonal
    /// branches converging downward to the root at the bottom.
    ///
    /// This is a convenience wrapper around [`LocatedTree::pretty_print_bottom_top_with`]. To keep the drawing
    /// compact, leaf values are rendered as just the hash (without retention flags) and parents show
    /// only their `[level,index]` label (the cached annotation is omitted).
    ///
    /// # Examples
    ///
    /// ```
    /// use std::sync::Arc;
    /// use incrementalmerkletree::{Address, Level};
    /// use shardtree::{LocatedTree, Node, Tree, RetentionFlags};
    ///
    /// let tree = LocatedTree::from_parts(
    ///     Address::from_parts(Level::from(1), 0),
    ///     Tree::parent(
    ///         None,
    ///         Tree::leaf(("a".to_string(), RetentionFlags::EPHEMERAL)),
    ///         Tree::leaf(("b".to_string(), RetentionFlags::MARKED)),
    ///     ),
    /// )
    /// .unwrap();
    ///
    /// assert_eq!(
    ///     tree.pretty_print_bottom_top(),
    ///     "[0,0]:a [0,1]:b\n    \\     /\n     \\   /\n      \\ /\n     [1,0]",
    /// );
    /// ```
    pub fn pretty_print_bottom_top(&self) -> String {
        self.pretty_print_bottom_top_with(
            |ann: &Option<Arc<H>>| ann.as_ref().map_or_else(String::new, |h| h.to_string()),
            |value: &(H, RetentionFlags)| value.0.to_string(),
        )
    }
}

/// A data structure describing the nature of a [`Node::Nil`] node in the tree that was introduced
/// as the consequence of an insertion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IncompleteAt {
    /// The address of the empty node.
    pub address: Address,
    /// A flag identifying whether or not the missing node is required in order to construct a
    /// witness for a node with [`MARKED`] retention.
    ///
    /// [`MARKED`]: RetentionFlags::MARKED
    pub required_for_witness: bool,
}

/// Validation errors that can occur during reconstruction of a Merkle frontier from
/// the state of a [`LocatedPrunableTree`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum FrontierError {
    /// An error representing that the number of ommers provided in frontier construction does not
    /// the expected length of the ommers list given the position.
    PositionMismatch { expected_ommers: u8 },
    /// An error representing that the position and/or list of ommers provided to frontier
    /// construction would result in a frontier that exceeds the maximum statically allowed depth
    /// of the tree. `depth` is the minimum tree depth that would be required in order for that
    /// tree to contain the position in question.
    MaxDepthExceeded { depth: u8 },
    /// The tree from which the frontier was being extracted is incomplete, and consequently no
    /// frontier can be computed.
    TreeIncomplete { address: Address },
    /// The tree from which the frontier was being extracted is corrupt; an invalid node was found
    /// at the given address.
    CorruptedData { address: Address },
}

impl From<incrementalmerkletree::frontier::FrontierError> for FrontierError {
    fn from(value: incrementalmerkletree::frontier::FrontierError) -> Self {
        use incrementalmerkletree::frontier::FrontierError::*;
        match value {
            PositionMismatch { expected_ommers } => {
                FrontierError::PositionMismatch { expected_ommers }
            }
            MaxDepthExceeded { depth } => FrontierError::MaxDepthExceeded { depth },
        }
    }
}

impl<H> LocatedPrunableTree<H>
where
    H: Hashable + Clone + PartialEq,
{
    /// Returns the maximum position at which a non-`Nil` leaf has been observed in the tree.
    ///
    /// Note that no actual leaf value may exist at this position, as it may have previously been
    /// pruned.
    pub fn max_position(&self) -> Option<Position> {
        /// Pre-condition: `addr` must be the address of `root`.
        fn go<H>(
            addr: Address,
            root: &Tree<Option<Arc<H>>, (H, RetentionFlags)>,
        ) -> Option<Position> {
            match &root.0 {
                Node::Nil => None,
                Node::Leaf { .. } => Some(addr.position_range_end() - 1),
                Node::Parent { ann, left, right } => {
                    if ann.is_some() {
                        Some(addr.max_position())
                    } else {
                        let (l_addr, r_addr) = addr
                            .children()
                            .expect("has children because we checked `root` is a parent");
                        go(r_addr, right.as_ref()).or_else(|| go(l_addr, left.as_ref()))
                    }
                }
            }
        }

        go(self.root_addr, &self.root)
    }

    /// Computes the root hash of this tree, truncated to the given position.
    ///
    /// If the tree contains any [`Node::Nil`] nodes corresponding to positions less than
    /// `truncate_at`, this will return an error containing the addresses of those nodes within the
    /// tree.
    pub fn root_hash(&self, truncate_at: Position) -> Result<H, Vec<Address>> {
        self.root.root_hash(self.root_addr, truncate_at)
    }

    /// Compute the root hash of this subtree, filling empty nodes along the rightmost path of the
    /// subtree with the empty root value for the given level.
    ///
    /// This should only be used for computing roots when it is known that no successor trees
    /// exist.
    ///
    /// If the tree contains any [`Node::Nil`] nodes that are to the left of filled nodes in the
    /// tree, this will return an error containing the addresses of those nodes.
    pub fn right_filled_root(&self) -> Result<H, Vec<Address>> {
        let truncate_at = self
            .max_position()
            .map_or_else(|| self.root_addr.position_range_start(), |pos| pos + 1);

        self.root_hash(truncate_at)
    }

    /// Returns the positions of marked leaves in the tree.
    pub fn marked_positions(&self) -> BTreeSet<Position> {
        /// Pre-condition: `root_addr` must be the address of `root`.
        fn go<H>(root_addr: Address, root: &PrunableTree<H>, acc: &mut BTreeSet<Position>)
        where
            H: Hashable + Clone + PartialEq,
        {
            match &root.0 {
                Node::Parent { left, right, .. } => {
                    let (l_addr, r_addr) = root_addr
                        .children()
                        .expect("has children because we checked `root` is a parent");
                    go(l_addr, left.as_ref(), acc);
                    go(r_addr, right.as_ref(), acc);
                }
                Node::Leaf { value } => {
                    if value.1.is_marked() && root_addr.level() == 0.into() {
                        acc.insert(Position::from(root_addr.index()));
                    }
                }
                _ => {}
            }
        }

        let mut result = BTreeSet::new();
        go(self.root_addr, &self.root, &mut result);
        result
    }

    /// Compute the witness for the leaf at the specified position.
    ///
    /// This tree will be truncated to the `truncate_at` position, and then empty roots
    /// corresponding to later positions will be filled by the [`Hashable::empty_root`]
    /// implementation for `H`.
    ///
    /// Returns either the witness for the leaf at the specified position, or an error that
    /// describes the causes of failure.
    pub fn witness(&self, position: Position, truncate_at: Position) -> Result<Vec<H>, QueryError> {
        /// Traverse down to the desired leaf position, and then construct
        /// the authentication path on the way back up.
        //
        /// Pre-condition: `root_addr` must be the address of `root`.
        fn go<H>(
            root: &PrunableTree<H>,
            root_addr: Address,
            position: Position,
            truncate_at: Position,
        ) -> Result<Vec<H>, Vec<Address>>
        where
            H: Hashable + Clone + PartialEq,
        {
            match &root.0 {
                Node::Parent { left, right, .. } => {
                    let (l_addr, r_addr) = root_addr
                        .children()
                        .expect("has children because we checked `root` is a parent");
                    if root_addr.level() > 1.into() {
                        let r_start = r_addr.position_range_start();
                        if position < r_start {
                            accumulate_result_with(
                                go(left.as_ref(), l_addr, position, truncate_at),
                                right.as_ref().root_hash(r_addr, truncate_at),
                                |mut witness, sibling_root| {
                                    witness.push(sibling_root);
                                    witness
                                },
                            )
                        } else {
                            // if the position we're witnessing is down the right-hand branch then
                            // we always set the truncation bound outside the range of leaves on the
                            // left, because we don't allow any empty nodes to the left
                            accumulate_result_with(
                                left.as_ref().root_hash(l_addr, r_start),
                                go(right.as_ref(), r_addr, position, truncate_at),
                                |sibling_root, mut witness| {
                                    witness.push(sibling_root);
                                    witness
                                },
                            )
                        }
                    } else {
                        // we handle the level 0 leaves here by adding the sibling of our desired
                        // leaf to the witness
                        if position.is_right_child() {
                            if right.is_marked_leaf() {
                                left.leaf_value()
                                    .map(|v| vec![v.clone()])
                                    .ok_or_else(|| vec![l_addr])
                            } else {
                                Err(vec![l_addr])
                            }
                        } else if left.is_marked_leaf() {
                            // If we have the left-hand leaf and the right-hand leaf is empty, we
                            // can fill it with the empty leaf, but only if we are truncating at
                            // a position to the left of the current position
                            if truncate_at <= position + 1 {
                                Ok(vec![H::empty_leaf()])
                            } else {
                                right
                                    .leaf_value()
                                    .map_or_else(|| Err(vec![r_addr]), |v| Ok(vec![v.clone()]))
                            }
                        } else {
                            Err(vec![r_addr])
                        }
                    }
                }
                _ => {
                    // if we encounter a nil or leaf node, we were unable to descend
                    // to the leaf at the desired position.
                    Err(vec![root_addr])
                }
            }
        }

        if self.root_addr.position_range().contains(&position) {
            go(&self.root, self.root_addr, position, truncate_at)
                .map_err(QueryError::TreeIncomplete)
        } else {
            Err(QueryError::NotContained(self.root_addr))
        }
    }

    /// Truncates this tree by discarding all data at positions greater than `position`.
    ///
    /// The leaf at `position`, and all data at lesser positions, is retained. Cached root
    /// annotations of parent nodes whose subtrees lose data in the truncation are discarded,
    /// since such an annotation is a hash over the parent's complete subtree, including the
    /// discarded data; subtrees lying entirely at or below `position` are retained unmodified,
    /// annotations included.
    ///
    /// Truncation is only possible at a position that the tree individually represents:
    /// returns `None` if `position` is outside the position range of this tree, if it falls in
    /// the interior of a pruned subtree whose leaves have been merged into a single hash (the
    /// hash incorporates data beyond `position`, and its constituent parts cannot be
    /// recovered), or if the tree contains no data at `position`. It is the caller's
    /// responsibility to select a position at which truncation is possible.
    pub fn truncate_to_position(&self, position: Position) -> Option<Self> {
        /// Pre-condition: `root_addr` must be the address of `root`.
        fn go<H>(
            position: Position,
            root_addr: Address,
            root: &PrunableTree<H>,
        ) -> Option<PrunableTree<H>>
        where
            H: Hashable + Clone + PartialEq,
        {
            if root_addr.max_position() <= position {
                // Nothing above `position` exists within this subtree, so it is retained
                // unmodified, along with any cached root annotation.
                return Some(root.clone());
            }
            match &root.0 {
                Node::Parent {
                    ann: _,
                    left,
                    right,
                } => {
                    // This node's subtree loses data in the truncation, so any cached root
                    // annotation for it (a hash over its complete subtree) is discarded.
                    let (l_child, r_child) = root_addr
                        .children()
                        .expect("has children because we checked `root` is a parent");
                    if position < r_child.position_range_start() {
                        // we are truncating within the range of the left node, so recurse
                        // to the left to truncate the left child and then reconstruct the
                        // node with `Nil` as the right sibling
                        go(position, l_child, left.as_ref())
                            .map(|left| Tree::unite(l_child.level(), None, left, Tree::empty()))
                    } else {
                        // we are truncating within the range of the right node, so recurse
                        // to the right to truncate the right child and then reconstruct the
                        // node with the left sibling unchanged
                        go(position, r_child, right.as_ref()).map(|right| {
                            Tree::unite(r_child.level(), None, left.as_ref().clone(), right)
                        })
                    }
                }
                // The truncation position falls in the interior of a pruned subtree whose
                // leaves have been merged into a single hash (the guard above establishes
                // that this subtree extends beyond `position`). The merged hash incorporates
                // data beyond the truncation position, and the constituent parts from which
                // a replacement hash could be computed are unrecoverable, so truncation at
                // this position is not possible.
                Node::Leaf { .. } => None,
                // The tree contains no data at `position`.
                Node::Nil => None,
            }
        }

        if self.root_addr.position_range().contains(&position) {
            go(position, self.root_addr, &self.root).map(|root| LocatedTree {
                root_addr: self.root_addr,
                root,
            })
        } else {
            None
        }
    }

    /// Removes cached nodes and annotations that commit to positions beyond `position`.
    ///
    /// Unlike [`Self::truncate_to_position`], this may discard a cached leaf that spans the
    /// boundary because the underlying shard data remains authoritative.
    pub(crate) fn truncate_cache_to_position(&self, position: Position) -> Self {
        /// Pre-condition: `root_addr` must be the address of `root`.
        fn go<H>(position: Position, root_addr: Address, root: &PrunableTree<H>) -> PrunableTree<H>
        where
            H: Hashable + Clone + PartialEq,
        {
            if position < root_addr.position_range_start() {
                Tree::empty()
            } else if root_addr.max_position() <= position {
                root.clone()
            } else {
                match &root.0 {
                    Node::Parent { left, right, .. } => {
                        let (l_child, r_child) = root_addr
                            .children()
                            .expect("has children because we checked `root` is a parent");
                        if position < r_child.position_range_start() {
                            Tree::unite(
                                l_child.level(),
                                None,
                                go(position, l_child, left.as_ref()),
                                Tree::empty(),
                            )
                        } else {
                            Tree::unite(
                                l_child.level(),
                                None,
                                left.as_ref().clone(),
                                go(position, r_child, right.as_ref()),
                            )
                        }
                    }
                    Node::Leaf { .. } | Node::Nil => Tree::empty(),
                }
            }
        }

        LocatedTree {
            root_addr: self.root_addr,
            root: go(position, self.root_addr, &self.root),
        }
    }

    /// Inserts a descendant subtree into this subtree, creating empty sibling nodes as necessary
    /// to fill out the tree.
    ///
    /// In the case that a leaf node would be replaced by an incomplete subtree, the resulting
    /// parent node will be annotated with the existing leaf value.
    ///
    /// Returns the updated tree, along with the addresses of any [`Node::Nil`] nodes that were
    /// inserted in the process of creating the parent nodes down to the insertion point, or an
    /// error if the specified subtree's root address is not in the range of valid descendants of
    /// the root node of this tree or if the insertion would result in a conflict between root
    /// hashes. A stored root (a leaf or a parent's cached annotation) conflicts with the root
    /// computed from the leaves inserted beneath it once those leaves form a complete subtree.
    ///
    /// At and below the root address of `subtree`, this method compares the two trees as
    /// [`PrunableTree::merge_checked`] does, and the address in the error is the address that
    /// `merge_checked` reports. Above that address, it compares a stored root of `self` with
    /// the children below it only when the insertion makes those children complete. It does
    /// not check a node of `self` that is not above, at, or below the root address of
    /// `subtree`.
    pub fn insert_subtree(
        &self,
        subtree: Self,
        contains_marked: bool,
    ) -> Result<(Self, Vec<IncompleteAt>), InsertionError> {
        /// A function to recursively dig into the tree, creating a path downward and introducing
        /// empty nodes as necessary until we can insert the provided subtree.
        ///
        /// Pre-condition: `root_addr` must be the address of `into`.
        #[allow(clippy::type_complexity)]
        fn go<H>(
            root_addr: Address,
            into: &PrunableTree<H>,
            subtree: LocatedPrunableTree<H>,
            contains_marked: bool,
        ) -> Result<(PrunableTree<H>, Vec<IncompleteAt>), InsertionError>
        where
            H: Hashable + Clone + PartialEq,
        {
            // An empty tree cannot replace any other type of tree.
            if subtree.root().is_nil() {
                Ok((into.clone(), vec![]))
            } else {
                // In the case that we are replacing a node entirely, we need to extend the
                // subtree up to the level of the node being replaced, adding Nil siblings
                // and recording the presence of those incomplete nodes when necessary
                let replacement = |ann: Option<Arc<H>>, mut node: LocatedPrunableTree<H>| {
                    // construct the replacement node bottom-up
                    let mut incomplete = vec![];
                    while node.root_addr.level() < root_addr.level() {
                        incomplete.push(IncompleteAt {
                            address: node.root_addr.sibling(),
                            required_for_witness: contains_marked,
                        });
                        let full = node.root;
                        node = LocatedTree {
                            root_addr: node.root_addr.parent(),
                            root: if node.root_addr.is_right_child() {
                                Tree::parent(None, Tree::empty(), full)
                            } else {
                                Tree::parent(None, full, Tree::empty())
                            },
                        };
                    }
                    (node.root.reannotate_root(ann), incomplete)
                };

                match into {
                    Tree(Node::Nil) => Ok(replacement(None, subtree)),
                    Tree(Node::Leaf {
                        value: (value, retention),
                    }) => {
                        if root_addr == subtree.root_addr {
                            // The current leaf is at the location we wish to transplant the root
                            // of the subtree being inserted, so we either replace the leaf
                            // entirely with the subtree, or reannotate the root so as to avoid
                            // discarding the existing leaf value.

                            if subtree.root.has_computable_root() {
                                Ok((
                                    if subtree.root.is_leaf() {
                                        // When replacing a leaf with a leaf, `REFERENCE` retention
                                        // will be discarded unless both leaves have `REFERENCE`
                                        // retention.
                                        subtree
                                            .root
                                            .try_map::<(H, RetentionFlags), InsertionError, _>(
                                                &|(v0, ret0)| {
                                                    if v0 == value {
                                                        let retention_result: RetentionFlags =
                                                            ((*retention | *ret0)
                                                                - RetentionFlags::REFERENCE)
                                                                | (RetentionFlags::REFERENCE
                                                                    & *retention
                                                                    & *ret0);
                                                        Ok((value.clone(), retention_result))
                                                    } else {
                                                        Err(InsertionError::Conflict(root_addr))
                                                    }
                                                },
                                            )?
                                    } else {
                                        // The existing leaf is replaced by a subtree with the
                                        // same root. The replacement is unannotated because the
                                        // root can be recomputed from the subtree.
                                        let subtree_root = subtree
                                            .root
                                            .root_hash(root_addr, root_addr.position_range_end())
                                            .map_err(|_| {
                                                InsertionError::InputMalformed(root_addr)
                                            })?;
                                        if &subtree_root != value {
                                            warn!(
                                                cur_root = ?value,
                                                new_root = ?subtree_root,
                                                "Insertion conflict",
                                            );
                                            return Err(InsertionError::Conflict(root_addr));
                                        }
                                        subtree.root
                                    },
                                    vec![],
                                ))
                            } else if subtree.root.node_value().iter().all(|v| v == &value) {
                                Ok((
                                    // at this point we statically know the root to be a parent
                                    subtree.root.reannotate_root(Some(Arc::new(value.clone()))),
                                    vec![],
                                ))
                            } else {
                                warn!(
                                    cur_root = ?value,
                                    new_root = ?subtree.root.node_value(),
                                    "Insertion conflict",
                                );
                                Err(InsertionError::Conflict(root_addr))
                            }
                        } else {
                            Ok(replacement(Some(Arc::new(value.clone())), subtree))
                        }
                    }
                    parent if root_addr == subtree.root_addr => {
                        // Merge the existing subtree with the subtree being inserted.
                        // A merge operation can't introduce any new incomplete roots.
                        parent
                            .clone()
                            .merge_checked(root_addr, subtree.root)
                            .map_err(InsertionError::from)
                            .map(|tree| (tree, vec![]))
                    }
                    Tree(Node::Parent { ann, left, right }) => {
                        // In this case, we have an existing parent but we need to dig down farther
                        // before we can insert the subtree that we're carrying for insertion.
                        let (l_addr, r_addr) = root_addr
                            .children()
                            .expect("has children because we checked `into` is a parent");
                        let (new_left, new_right, prev_child, incomplete) =
                            if l_addr.contains(&subtree.root_addr) {
                                let (new_left, incomplete) =
                                    go(l_addr, left.as_ref(), subtree, contains_marked)?;
                                (new_left, right.as_ref().clone(), left, incomplete)
                            } else {
                                let (new_right, incomplete) =
                                    go(r_addr, right.as_ref(), subtree, contains_marked)?;
                                (left.as_ref().clone(), new_right, right, incomplete)
                            };
                        // Insertion does not change the root of a child whose root was
                        // already computable, so the annotation only needs to be checked
                        // when the modified child was previously incomplete.
                        if ann.is_some() && !prev_child.has_computable_root() {
                            PrunableTree::check_annotation(root_addr, ann, &new_left, &new_right)?;
                        }
                        Ok((
                            Tree::unite(root_addr.level() - 1, ann.clone(), new_left, new_right),
                            incomplete,
                        ))
                    }
                }
            }
        }

        let max_position = self.max_position();
        trace!(
            max_position = ?max_position,
            tree = ?self,
            to_insert = ?subtree,
            "Current shard"
        );
        let LocatedTree { root_addr, root } = self;
        if root_addr.contains(&subtree.root_addr) {
            go(*root_addr, root, subtree, contains_marked).map(|(root, incomplete)| {
                let new_tree = LocatedTree {
                    root_addr: *root_addr,
                    root,
                };
                assert!(new_tree.max_position() >= max_position);
                (new_tree, incomplete)
            })
        } else {
            Err(InsertionError::NotContained(subtree.root_addr))
        }
    }

    /// Append a single value at the first available position in the tree.
    ///
    /// Prefer to use [`Self::batch_append`] or [`Self::batch_insert`] when appending multiple
    /// values, as these operations require fewer traversals of the tree than are necessary when
    /// performing multiple sequential calls to [`Self::append`].
    pub fn append<C>(
        &self,
        value: H,
        retention: Retention<C>,
    ) -> Result<(Self, Position, Option<C>), InsertionError>
    where
        C: Clone + Ord,
    {
        let checkpoint_id = if let Retention::Checkpoint { id, .. } = &retention {
            Some(id.clone())
        } else {
            None
        };

        self.batch_append(Some((value, retention)).into_iter())
            // We know that the max insert position will have been incremented by one.
            .and_then(|r| {
                let mut r = r.expect("We know the iterator to have been nonempty.");
                if r.remainder.next().is_some() {
                    Err(InsertionError::TreeFull)
                } else {
                    Ok((r.subtree, r.max_insert_position, checkpoint_id))
                }
            })
    }

    // Constructs a pair of trees that contain the leaf and ommers of the given frontier. The first
    // element of the result is a tree with its root at a level less than or equal to `split_at`;
    // the second element is a tree with its leaves at level `split_at` that is only returned if
    // the frontier contains sufficient data to fill the first tree to the `split_at` level.
    fn from_frontier<C>(
        frontier: NonEmptyFrontier<H>,
        leaf_retention: &Retention<C>,
        split_at: Level,
    ) -> (Self, Option<Self>) {
        let (position, leaf, ommers) = frontier.into_parts();
        Self::from_frontier_parts(position, leaf, ommers.into_iter(), leaf_retention, split_at)
    }

    // Permits construction of a subtree from legacy `CommitmentTree` data that may
    // have inaccurate position information (e.g. in the case that the tree is the
    // cursor for an `IncrementalWitness`).
    pub(crate) fn from_frontier_parts<C>(
        position: Position,
        leaf: H,
        mut ommers: impl Iterator<Item = H>,
        leaf_retention: &Retention<C>,
        split_at: Level,
    ) -> (Self, Option<Self>) {
        let mut addr = Address::from(position);
        let mut subtree = Tree::leaf((leaf, leaf_retention.into()));

        while addr.level() < split_at {
            if addr.is_left_child() {
                // the current address is a left child, so create a parent with
                // an empty right-hand tree
                subtree = Tree::parent(None, subtree, Tree::empty());
            } else if let Some(left) = ommers.next() {
                // the current address corresponds to a right child, so create a parent that
                // takes the left sibling to that child from the ommers
                subtree =
                    Tree::parent(None, Tree::leaf((left, RetentionFlags::EPHEMERAL)), subtree);
            } else {
                break;
            }

            addr = addr.parent();
        }

        let located_subtree = LocatedTree {
            root_addr: addr,
            root: subtree,
        };

        let located_supertree = if located_subtree.root_addr().level() == split_at {
            let mut addr = located_subtree.root_addr();
            let mut supertree = None;
            for left in ommers {
                // build up the left-biased tree until we get a right-hand node
                while addr.is_left_child() {
                    supertree = supertree.map(|t| Tree::parent(None, t, Tree::empty()));
                    addr = addr.parent();
                }

                // once we have a right-hand root, add a parent with the current ommer as the
                // left-hand sibling
                supertree = Some(Tree::parent(
                    None,
                    Tree::leaf((left, RetentionFlags::EPHEMERAL)),
                    supertree.unwrap_or_else(Tree::empty),
                ));
                addr = addr.parent();
            }

            supertree.map(|t| LocatedTree {
                root_addr: addr,
                root: t,
            })
        } else {
            // if there were not enough ommers available from the frontier to reach the address
            // of the root of this tree, there is no contribution to the cap
            None
        };

        (located_subtree, located_supertree)
    }

    /// Inserts leaves and subtree roots from the provided frontier into this tree, up to the level
    /// of this tree's root.
    ///
    /// Returns the updated tree, along with a [`LocatedPrunableTree`] containing only the remainder
    /// of the frontier's ommers that had addresses at levels greater than the root of this tree.
    ///
    /// Returns an error in the following cases:
    /// * the leaf node of `frontier` is at a position that is not contained within this tree's
    ///   position range
    /// * a conflict occurs where an ommer of the frontier being inserted does not match the
    ///   existing value for that node
    pub fn insert_frontier_nodes<C>(
        &self,
        frontier: NonEmptyFrontier<H>,
        leaf_retention: &Retention<C>,
    ) -> Result<(Self, Option<Self>), InsertionError> {
        let subtree_range = self.root_addr.position_range();
        if subtree_range.contains(&frontier.position()) {
            let leaf_is_marked = leaf_retention.is_marked();
            let (subtree, supertree) =
                Self::from_frontier(frontier, leaf_retention, self.root_addr.level());

            let subtree = self.insert_subtree(subtree, leaf_is_marked)?.0;

            Ok((subtree, supertree))
        } else {
            Err(InsertionError::OutOfRange(
                frontier.position(),
                subtree_range,
            ))
        }
    }

    /// Clears the specified retention flags at all positions specified, pruning any branches
    /// that no longer need to be retained.
    ///
    /// - Preconditions: none.
    /// - Inputs: `to_clear` maps each position to the retention flags to clear at that
    ///   position.
    /// - Outputs: this tree without those flags. One leaf replaces each pair of sibling leaves
    ///   that the tree no longer needs to keep.
    /// - Side effects:
    ///   - Calls [`Hashable::combine_pairs`] at most once for each level of the tree. Does not
    ///     call [`Hashable::combine`].
    ///   - Panics if `Hashable::combine_pairs` does not return exactly one node for each pair.
    pub fn clear_flags(&self, to_clear: BTreeMap<Position, RetentionFlags>) -> Self {
        /// Pre-condition: `root_addr` must be the address of `root`.
        fn go<'a, H>(
            to_clear: &[(Position, RetentionFlags)],
            root_addr: Address,
            root: &'a PrunableTree<H>,
            hashes: &mut DeferredHashes<'a, H>,
        ) -> DeferredTree<'a, H> {
            if to_clear.is_empty() {
                // nothing to do, so we just return the root
                DeferredTree::Unchanged(root)
            } else {
                match &root.0 {
                    Node::Parent { ann, left, right } => {
                        let (l_addr, r_addr) = root_addr
                            .children()
                            .expect("has children because we checked `root` is a parent");

                        let p = to_clear.partition_point(|(p, _)| p < &l_addr.position_range_end());
                        trace!(
                            "Tree::unite at {:?}, partitioned: {:?} {:?}",
                            root_addr,
                            &to_clear[0..p],
                            &to_clear[p..],
                        );
                        let left = go(&to_clear[0..p], l_addr, left, hashes);
                        let right = go(&to_clear[p..], r_addr, right, hashes);
                        DeferredTree::unite(hashes, l_addr.level(), ann, left, right)
                    }
                    Node::Leaf { value: (h, r) } => {
                        trace!("In {:?}, clearing {:?}", root_addr, to_clear);
                        // A single-position branch descends to the level-0 leaf it targets.
                        // A folded leaf (a subtree pruned to one annotated node) can hold
                        // several `to_clear` positions instead. `unite` only folds an
                        // ephemeral left child under an unmarked right, so a folded leaf
                        // carries at most the rightmost position's checkpoint flag and never
                        // a mark. The other positions were already pruned, so clearing the
                        // union of the requested flags drops the live flag and no-ops the rest.
                        let cleared = to_clear
                            .iter()
                            .fold(RetentionFlags::empty(), |acc, (_, flags)| acc | *flags);
                        DeferredTree::Leaf(DeferredHash::Known(h), *r & !cleared)
                    }
                    Node::Nil => DeferredTree::Nil,
                }
            }
        }

        // Whether one leaf replaces two leaves depends only on their flags. So this method
        // first decides which leaves to merge, and then hashes the merged pairs of each level
        // with one call.
        let to_clear = to_clear.into_iter().collect::<Vec<_>>();
        let mut hashes = DeferredHashes::new();
        let cleared = go(&to_clear, self.root_addr, &self.root, &mut hashes);
        Self {
            root_addr: self.root_addr,
            root: cleared.into_tree(&hashes.compute()),
        }
    }

    #[cfg(test)]
    pub(crate) fn flag_positions(&self) -> BTreeMap<Position, RetentionFlags> {
        fn go<H>(
            root: &PrunableTree<H>,
            root_addr: Address,
            acc: &mut BTreeMap<Position, RetentionFlags>,
        ) {
            match &root.0 {
                Node::Parent { left, right, .. } => {
                    let (l_addr, r_addr) = root_addr
                        .children()
                        .expect("A parent node cannot appear at level 0");
                    go(left, l_addr, acc);
                    go(right, r_addr, acc);
                }
                Node::Leaf { value } if value.1 != RetentionFlags::EPHEMERAL => {
                    acc.insert(root_addr.max_position(), value.1);
                }
                _ => (),
            }
        }

        let mut result = BTreeMap::new();
        go(&self.root, self.root_addr, &mut result);
        result
    }

    /// Returns the position, leaf hash, and ommers for the frontier of this tree, `Ok(None)` if
    /// the tree is empty, or `Err(())` if the frontier cannot be computed due to missing data.
    ///
    /// The returned ommers cover only the levels within this tree (from level 0 up to
    /// but not including this tree's root level). This is a building block for
    /// [`crate::ShardTree::frontier`] which extends the ommers to the full tree depth.
    pub(crate) fn frontier_ommers(&self) -> Result<Option<(Position, H, Vec<H>)>, FrontierError> {
        /// Traverses the rightmost path of the tree, collecting the frontier leaf and ommers.
        /// Returns `(position, leaf_hash, ommers)` with ommers ordered from lowest to highest
        /// level, or `None` if the frontier cannot be extracted.
        ///
        /// Pre-condition: `addr` must be the address of `root`.
        fn go<H>(
            address: Address,
            root: &PrunableTree<H>,
        ) -> Result<Option<(Position, H, Vec<H>)>, FrontierError>
        where
            H: Hashable + Clone + PartialEq,
        {
            match &root.0 {
                Node::Nil => Err(FrontierError::TreeIncomplete { address }),
                Node::Leaf { value: (h, _) } => {
                    if address.level() == Level::ZERO {
                        Ok(Some((Position::from(address.index()), h.clone(), vec![])))
                    } else {
                        // A leaf above level 0 is a pruned subtree; we cannot extract
                        // the frontier leaf or internal ommers.
                        Err(FrontierError::TreeIncomplete { address })
                    }
                }
                Node::Parent { left, right, .. } => {
                    let (l_addr, r_addr) = address
                        .children()
                        .ok_or(FrontierError::CorruptedData { address })?;

                    if right.0.is_nil() {
                        // Right subtree is empty; the frontier is in the left subtree
                        // and no ommer is needed at this level.
                        go(l_addr, left)
                    } else {
                        // Right subtree is populated; the frontier is within it.
                        // The left subtree's root hash becomes an ommer.
                        go(r_addr, right)?
                            .map(|(pos, leaf, mut ommers)| {
                                let left_hash = left
                                    .root_hash(l_addr, r_addr.position_range_start())
                                    .map_err(|_| FrontierError::TreeIncomplete {
                                        address: l_addr,
                                    })?;
                                ommers.push(left_hash);
                                Ok((pos, leaf, ommers))
                            })
                            .transpose()
                    }
                }
            }
        }

        if self.root.is_nil() {
            Ok(None)
        } else {
            go(self.root_addr, &self.root)
        }
    }

    /// Returns the Merkle frontier of the tree, if the tree is nonempty and has no `Nil` leaves
    /// prior to the leaf at the greatest position.
    pub fn frontier(&self) -> Result<Option<NonEmptyFrontier<H>>, FrontierError> {
        self.frontier_ommers()?
            .map(|(position, leaf, ommers)| NonEmptyFrontier::from_parts(position, leaf, ommers))
            .transpose()
            .map_err(FrontierError::from)
    }
}

// We need an applicative functor for Result for this function so that we can correctly
// accumulate errors, but we don't have one so we just write a special- cased version here.
fn accumulate_result_with<A, B, C>(
    left: Result<A, Vec<Address>>,
    right: Result<B, Vec<Address>>,
    combine_success: impl FnOnce(A, B) -> C,
) -> Result<C, Vec<Address>> {
    match (left, right) {
        (Ok(a), Ok(b)) => Ok(combine_success(a, b)),
        (Err(mut xs), Err(mut ys)) => {
            xs.append(&mut ys);
            Err(xs)
        }
        (Ok(_), Err(xs)) => Err(xs),
        (Err(xs), Ok(_)) => Err(xs),
    }
}

#[cfg(test)]
mod tests {
    use assert_matches::assert_matches;
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::Arc;

    use incrementalmerkletree::{
        frontier::{
            testing::{arb_test_node, TestNode},
            NonEmptyFrontier,
        },
        Address, Hashable, Level, Position,
    };
    use proptest::prelude::{prop_assert, prop_assert_eq, Just, Strategy};
    use proptest::proptest;

    use super::{LocatedPrunableTree, PrunableTree, RetentionFlags};
    use crate::{
        error::{InsertionError, QueryError},
        prunable::{FrontierError, MergeError},
        testing::{arb_char_str, arb_prunable_tree, arb_retention_flags},
        tree::{
            tests::{leaf, nil, parent},
            LocatedTree, Tree,
        },
    };

    #[test]
    fn root() {
        let t: PrunableTree<String> = parent(
            leaf(("a".to_string(), RetentionFlags::EPHEMERAL)),
            leaf(("b".to_string(), RetentionFlags::EPHEMERAL)),
        );

        assert_eq!(
            t.root_hash(Address::from_parts(Level::from(1), 0), Position::from(2)),
            Ok("ab".to_string())
        );

        let t0 = parent(nil(), t.clone());
        assert_eq!(
            t0.root_hash(Address::from_parts(Level::from(2), 0), Position::from(4)),
            Err(vec![Address::from_parts(Level::from(1), 0)])
        );

        // Check root computation with truncation
        let t1 = parent(t, nil());
        assert_eq!(
            t1.root_hash(Address::from_parts(Level::from(2), 0), Position::from(2)),
            Ok("ab__".to_string())
        );
        assert_eq!(
            t1.root_hash(Address::from_parts(Level::from(2), 0), Position::from(3)),
            Err(vec![Address::from_parts(Level::from(1), 1)])
        );
    }

    #[test]
    fn marked_positions() {
        let t: PrunableTree<String> = parent(
            leaf(("a".to_string(), RetentionFlags::EPHEMERAL)),
            leaf(("b".to_string(), RetentionFlags::MARKED)),
        );
        assert_eq!(
            t.marked_positions(Address::from_parts(Level::from(1), 0)),
            BTreeSet::from([Position::from(1)])
        );

        let t0 = parent(t.clone(), t);
        assert_eq!(
            t0.marked_positions(Address::from_parts(Level::from(2), 1)),
            BTreeSet::from([Position::from(5), Position::from(7)])
        );
    }

    #[test]
    fn prune() {
        let t: PrunableTree<String> = parent(
            leaf(("a".to_string(), RetentionFlags::EPHEMERAL)),
            leaf(("b".to_string(), RetentionFlags::EPHEMERAL)),
        );

        assert_eq!(
            t.clone().prune(Level::from(1)),
            leaf(("ab".to_string(), RetentionFlags::EPHEMERAL))
        );

        let t0 = parent(leaf(("c".to_string(), RetentionFlags::MARKED)), t);
        assert_eq!(
            t0.prune(Level::from(2)),
            parent(
                leaf(("c".to_string(), RetentionFlags::MARKED)),
                leaf(("ab".to_string(), RetentionFlags::EPHEMERAL))
            )
        );
    }

    #[test]
    fn prune_hashes_merged_leaves_at_their_own_level() {
        // `TestNode::combine` depends on the level, so a hash at the level of the parent gives
        // another value.
        let (a, b) = (TestNode(1), TestNode(2));
        let tree: PrunableTree<TestNode> = parent(
            leaf((a, RetentionFlags::EPHEMERAL)),
            leaf((b, RetentionFlags::EPHEMERAL)),
        );

        assert_eq!(
            tree.prune(Level::from(1)),
            leaf((
                TestNode::combine(Level::from(0), &a, &b),
                RetentionFlags::EPHEMERAL
            ))
        );
    }

    /// Returns the complete tree that has `leaves` as its leaves, in order.
    ///
    /// - Preconditions: the number of leaves is a power of two.
    /// - Inputs: `leaves` holds the value and the retention flags of each leaf.
    /// - Outputs: the tree. No parent node of the tree has an annotation.
    /// - Side effects: none.
    fn complete_tree<H: Clone>(leaves: &[(H, RetentionFlags)]) -> PrunableTree<H> {
        match leaves {
            [] => nil(),
            [single] => leaf(single.clone()),
            _ => {
                let (left, right) = leaves.split_at(leaves.len() / 2);
                parent(complete_tree(left), complete_tree(right))
            }
        }
    }

    proptest! {
        #[test]
        fn prune_keeps_the_root_of_a_complete_tree(
            (height, leaves) in (0u8..=6).prop_flat_map(|height| {
                let leaf = (arb_test_node(), arb_retention_flags());
                (Just(height), proptest::collection::vec(leaf, 1usize << height))
            })
        ) {
            let root_addr = Address::from_parts(Level::from(height), 0);
            let root_of = |tree: &PrunableTree<TestNode>| {
                tree.root_hash(root_addr, root_addr.position_range_end())
            };

            let tree = complete_tree(&leaves);
            let root = root_of(&tree);
            prop_assert!(root.is_ok());
            prop_assert_eq!(root_of(&tree.prune(Level::from(height))), root);
        }
    }

    #[test]
    fn truncate_cache_to_position_discards_nodes_that_span_cut() {
        let root_addr = Address::from_parts(2.into(), 0);
        let tree: LocatedPrunableTree<String> = LocatedTree {
            root_addr,
            root: parent(
                parent(
                    leaf(("a".to_string(), RetentionFlags::EPHEMERAL)),
                    leaf(("b".to_string(), RetentionFlags::EPHEMERAL)),
                ),
                leaf(("cd".to_string(), RetentionFlags::EPHEMERAL)),
            ),
        };
        assert_eq!(
            tree.truncate_cache_to_position(Position::from(2)),
            LocatedTree {
                root_addr,
                root: parent(
                    parent(
                        leaf(("a".to_string(), RetentionFlags::EPHEMERAL)),
                        leaf(("b".to_string(), RetentionFlags::EPHEMERAL)),
                    ),
                    nil(),
                ),
            }
        );

        let annotated: LocatedPrunableTree<String> = LocatedTree {
            root_addr,
            root: Tree::parent(
                Some(Arc::new("abcd".to_string())),
                Tree::parent(
                    Some(Arc::new("ab".to_string())),
                    leaf(("a".to_string(), RetentionFlags::EPHEMERAL)),
                    leaf(("b".to_string(), RetentionFlags::EPHEMERAL)),
                ),
                parent(
                    leaf(("c".to_string(), RetentionFlags::EPHEMERAL)),
                    leaf(("d".to_string(), RetentionFlags::EPHEMERAL)),
                ),
            ),
        };
        assert_eq!(
            annotated.truncate_cache_to_position(Position::from(2)),
            LocatedTree {
                root_addr,
                root: Tree::parent(
                    None,
                    Tree::parent(
                        Some(Arc::new("ab".to_string())),
                        leaf(("a".to_string(), RetentionFlags::EPHEMERAL)),
                        leaf(("b".to_string(), RetentionFlags::EPHEMERAL)),
                    ),
                    parent(leaf(("c".to_string(), RetentionFlags::EPHEMERAL)), nil()),
                ),
            }
        );
    }

    #[test]
    fn truncate_to_position_discards_annotations() {
        // A cached annotation on a parent node is a hash over the parent's complete
        // subtree — including any data above the truncation position — so truncation
        // along a path through an annotated parent must discard the annotation.
        let t: LocatedPrunableTree<String> = LocatedTree {
            root_addr: Address::from_parts(Level::from(2), 0),
            root: Tree::parent(
                Some(Arc::new("abcd".to_string())),
                parent(
                    leaf(("a".to_string(), RetentionFlags::EPHEMERAL)),
                    leaf(("b".to_string(), RetentionFlags::EPHEMERAL)),
                ),
                parent(
                    leaf(("c".to_string(), RetentionFlags::EPHEMERAL)),
                    leaf(("d".to_string(), RetentionFlags::EPHEMERAL)),
                ),
            ),
        };

        let truncated = t
            .truncate_to_position(Position::from(1))
            .expect("position is in range");
        assert_eq!(
            truncated.root,
            Tree::parent(
                None,
                parent(
                    leaf(("a".to_string(), RetentionFlags::EPHEMERAL)),
                    leaf(("b".to_string(), RetentionFlags::EPHEMERAL)),
                ),
                nil()
            )
        );

        // Truncating at the tree's max position removes nothing: the tree is retained
        // unchanged, including its cached annotations.
        let untouched = t
            .truncate_to_position(Position::from(3))
            .expect("position is in range");
        assert_eq!(untouched.root, t.root);
    }

    #[test]
    fn truncate_to_position_fails_inside_pruned_subtree() {
        // When the truncation position falls in the interior of a pruned subtree whose
        // leaves have been merged into a single hash, the merged hash incorporates data
        // above the truncation position and its constituent parts cannot be recovered:
        // truncation at that position must be refused. It is the caller's responsibility
        // to select a position at which truncation is possible.
        let t: LocatedPrunableTree<String> = LocatedTree {
            root_addr: Address::from_parts(Level::from(2), 0),
            root: parent(
                leaf(("ab".to_string(), RetentionFlags::EPHEMERAL)),
                leaf(("cd".to_string(), RetentionFlags::EPHEMERAL)),
            ),
        };

        assert_eq!(t.truncate_to_position(Position::from(0)), None);

        // Truncating at the merged node's max position retains it whole.
        let truncated = t
            .truncate_to_position(Position::from(1))
            .expect("position is in range");
        assert_eq!(
            truncated.root,
            parent(leaf(("ab".to_string(), RetentionFlags::EPHEMERAL)), nil())
        );
    }

    #[test]
    fn truncate_cache_to_position_discards_boundary_spanning_nodes() {
        // The cache variant used for the cap discards a node whose merged hash spans
        // the truncation boundary, along with everything above it, instead of refusing
        // as `truncate_to_position` does on the same tree: every node in such a
        // structure is a cache of data recoverable from elsewhere.
        let t: LocatedPrunableTree<String> = LocatedTree {
            root_addr: Address::from_parts(Level::from(2), 0),
            root: parent(
                leaf(("ab".to_string(), RetentionFlags::EPHEMERAL)),
                leaf(("cd".to_string(), RetentionFlags::EPHEMERAL)),
            ),
        };

        assert_eq!(t.truncate_cache_to_position(Position::from(0)).root, nil());
        assert_eq!(
            t.truncate_cache_to_position(Position::from(1)).root,
            parent(leaf(("ab".to_string(), RetentionFlags::EPHEMERAL)), nil())
        );
        assert_eq!(t.truncate_cache_to_position(Position::from(3)).root, t.root);
    }

    #[test]
    fn merge_checked() {
        let t0: PrunableTree<String> =
            parent(leaf(("a".to_string(), RetentionFlags::EPHEMERAL)), nil());

        let t1: PrunableTree<String> =
            parent(nil(), leaf(("b".to_string(), RetentionFlags::EPHEMERAL)));

        assert_eq!(
            t0.clone()
                .merge_checked(Address::from_parts(1.into(), 0), t1.clone()),
            Ok(leaf(("ab".to_string(), RetentionFlags::EPHEMERAL)))
        );

        let t2: PrunableTree<String> =
            parent(leaf(("c".to_string(), RetentionFlags::EPHEMERAL)), nil());
        assert_eq!(
            t0.clone()
                .merge_checked(Address::from_parts(1.into(), 0), t2.clone()),
            Err(MergeError::Conflict(Address::from_parts(0.into(), 0)))
        );

        let t3: PrunableTree<String> = parent(t0, t2);
        let t4: PrunableTree<String> = parent(t1.clone(), t1);

        assert_eq!(
            t3.merge_checked(Address::from_parts(2.into(), 0), t4),
            Ok(leaf(("abcb".to_string(), RetentionFlags::EPHEMERAL)))
        );
    }

    #[test]
    fn merge_checked_flags() {
        let t0: PrunableTree<String> = leaf(("a".to_string(), RetentionFlags::EPHEMERAL));
        let t1: PrunableTree<String> = leaf(("a".to_string(), RetentionFlags::MARKED));
        let t2: PrunableTree<String> = leaf(("a".to_string(), RetentionFlags::CHECKPOINT));

        assert_eq!(
            t0.merge_checked(Address::from_parts(1.into(), 0), t1.clone()),
            Ok(t1.clone()),
        );

        assert_eq!(
            t1.merge_checked(Address::from_parts(1.into(), 0), t2),
            Ok(leaf((
                "a".to_string(),
                RetentionFlags::MARKED | RetentionFlags::CHECKPOINT,
            ))),
        );
    }

    #[test]
    fn located_insert_subtree() {
        let t: LocatedPrunableTree<String> = LocatedTree {
            root_addr: Address::from_parts(3.into(), 1),
            root: parent(
                leaf(("abcd".to_string(), RetentionFlags::EPHEMERAL)),
                parent(nil(), leaf(("gh".to_string(), RetentionFlags::EPHEMERAL))),
            ),
        };

        assert_eq!(
            t.insert_subtree(
                LocatedTree {
                    root_addr: Address::from_parts(1.into(), 6),
                    root: parent(leaf(("e".to_string(), RetentionFlags::MARKED)), nil())
                },
                true
            ),
            Ok((
                LocatedTree {
                    root_addr: Address::from_parts(3.into(), 1),
                    root: parent(
                        leaf(("abcd".to_string(), RetentionFlags::EPHEMERAL)),
                        parent(
                            parent(leaf(("e".to_string(), RetentionFlags::MARKED)), nil()),
                            leaf(("gh".to_string(), RetentionFlags::EPHEMERAL))
                        )
                    )
                },
                vec![]
            ))
        );
    }

    #[test]
    fn located_insert_subtree_prevents_leaf_overwrite_conflict() {
        let t: LocatedPrunableTree<String> = LocatedTree {
            root_addr: Address::from_parts(2.into(), 1),
            root: parent(leaf(("a".to_string(), RetentionFlags::MARKED)), nil()),
        };

        let conflict_addr = Address::from_parts(1.into(), 2);
        assert_eq!(
            t.insert_subtree(
                LocatedTree {
                    root_addr: conflict_addr,
                    root: leaf(("b".to_string(), RetentionFlags::EPHEMERAL)),
                },
                false,
            ),
            Err(InsertionError::Conflict(conflict_addr)),
        );
    }

    #[test]
    fn located_witness() {
        let t: LocatedPrunableTree<String> = LocatedTree {
            root_addr: Address::from_parts(3.into(), 0),
            root: parent(
                leaf(("abcd".to_string(), RetentionFlags::EPHEMERAL)),
                parent(
                    parent(
                        leaf(("e".to_string(), RetentionFlags::MARKED)),
                        leaf(("f".to_string(), RetentionFlags::EPHEMERAL)),
                    ),
                    leaf(("gh".to_string(), RetentionFlags::EPHEMERAL)),
                ),
            ),
        };

        assert_eq!(
            t.witness(4.into(), 8.into()),
            Ok(vec!["f", "gh", "abcd"]
                .into_iter()
                .map(|s| s.to_string())
                .collect())
        );
        assert_eq!(
            t.witness(4.into(), 6.into()),
            Ok(vec!["f", "__", "abcd"]
                .into_iter()
                .map(|s| s.to_string())
                .collect())
        );
        assert_eq!(
            t.witness(4.into(), 7.into()),
            Err(QueryError::TreeIncomplete(vec![Address::from_parts(
                1.into(),
                3
            )]))
        );
    }

    #[test]
    fn frontier_empty_tree() {
        let t: LocatedPrunableTree<String> = LocatedTree {
            root_addr: Address::from_parts(2.into(), 0),
            root: nil(),
        };
        assert_eq!(t.frontier(), Ok(None));
    }

    #[test]
    fn frontier_single_leaf() {
        // A single leaf at position 0
        let t: LocatedPrunableTree<String> = LocatedTree {
            root_addr: Address::from_parts(0.into(), 0),
            root: leaf(("a".to_string(), RetentionFlags::EPHEMERAL)),
        };
        assert_eq!(
            t.frontier(),
            Ok(Some(
                NonEmptyFrontier::from_parts(Position::from(0), "a".to_string(), vec![]).unwrap()
            ))
        );
    }

    #[test]
    fn frontier_two_leaves() {
        // Positions 0 and 1 populated
        let t: LocatedPrunableTree<String> = LocatedTree {
            root_addr: Address::from_parts(1.into(), 0),
            root: parent(
                leaf(("a".to_string(), RetentionFlags::EPHEMERAL)),
                leaf(("b".to_string(), RetentionFlags::EPHEMERAL)),
            ),
        };
        // Position 1 = binary 1: ommer at level 0 = "a"
        assert_eq!(
            t.frontier(),
            Ok(Some(
                NonEmptyFrontier::from_parts(
                    Position::from(1),
                    "b".to_string(),
                    vec!["a".to_string()]
                )
                .unwrap()
            ))
        );
    }

    #[test]
    fn frontier_left_only() {
        // Only left child populated (position 0), right is Nil
        let t: LocatedPrunableTree<String> = LocatedTree {
            root_addr: Address::from_parts(1.into(), 0),
            root: parent(leaf(("a".to_string(), RetentionFlags::EPHEMERAL)), nil()),
        };
        // Position 0, no ommers
        assert_eq!(
            t.frontier(),
            Ok(Some(
                NonEmptyFrontier::from_parts(Position::from(0), "a".to_string(), vec![]).unwrap()
            ))
        );
    }

    #[test]
    fn frontier_deeper_tree() {
        // Positions 0-5 populated at level 3
        //           root
        //          /    \
        //       (l2,0)  (l2,1)
        //       / \      / \
        //     ab   cd   ef  Nil
        let t: LocatedPrunableTree<String> = LocatedTree {
            root_addr: Address::from_parts(3.into(), 0),
            root: parent(
                parent(
                    parent(
                        leaf(("a".to_string(), RetentionFlags::EPHEMERAL)),
                        leaf(("b".to_string(), RetentionFlags::EPHEMERAL)),
                    ),
                    parent(
                        leaf(("c".to_string(), RetentionFlags::EPHEMERAL)),
                        leaf(("d".to_string(), RetentionFlags::EPHEMERAL)),
                    ),
                ),
                parent(
                    parent(
                        leaf(("e".to_string(), RetentionFlags::EPHEMERAL)),
                        leaf(("f".to_string(), RetentionFlags::EPHEMERAL)),
                    ),
                    nil(),
                ),
            ),
        };

        // Position 5 = binary 101: ommers at levels 0 and 2
        // Level 0 ommer: "e" (sibling of "f")
        // Level 2 ommer: hash of left subtree = "abcd"
        assert_eq!(
            t.frontier(),
            Ok(Some(
                NonEmptyFrontier::from_parts(
                    Position::from(5),
                    "f".to_string(),
                    vec!["e".to_string(), "abcd".to_string()]
                )
                .unwrap()
            ))
        );
    }

    #[test]
    fn frontier_with_pruned_left_sibling() {
        // Left subtree is a pruned leaf (at level > 0), right subtree has detail
        //        root (level 3)
        //       /        \
        //   "abcd"     (l2,1)
        //  (pruned)     / \
        //             ef   Nil
        let t: LocatedPrunableTree<String> = LocatedTree {
            root_addr: Address::from_parts(3.into(), 0),
            root: parent(
                leaf(("abcd".to_string(), RetentionFlags::EPHEMERAL)),
                parent(
                    parent(
                        leaf(("e".to_string(), RetentionFlags::EPHEMERAL)),
                        leaf(("f".to_string(), RetentionFlags::EPHEMERAL)),
                    ),
                    nil(),
                ),
            ),
        };

        // The pruned left sibling's hash "abcd" should be used as the level-2 ommer
        assert_eq!(
            t.frontier(),
            Ok(Some(
                NonEmptyFrontier::from_parts(
                    Position::from(5),
                    "f".to_string(),
                    vec!["e".to_string(), "abcd".to_string()]
                )
                .unwrap()
            ))
        );
    }

    #[test]
    fn frontier_with_nil_left_sibling() {
        // Left subtree is Nil (incomplete), right has the frontier
        let t: LocatedPrunableTree<String> = LocatedTree {
            root_addr: Address::from_parts(2.into(), 0),
            root: parent(
                nil(),
                parent(
                    leaf(("c".to_string(), RetentionFlags::EPHEMERAL)),
                    leaf(("d".to_string(), RetentionFlags::EPHEMERAL)),
                ),
            ),
        };

        // Should return None because the left sibling is Nil (incomplete)
        assert_matches!(t.frontier(), Err(FrontierError::TreeIncomplete { .. }));
    }

    #[test]
    fn frontier_pruned_rightmost_subtree() {
        // Rightmost path hits a pruned leaf at level > 0
        let t: LocatedPrunableTree<String> = LocatedTree {
            root_addr: Address::from_parts(2.into(), 0),
            root: parent(
                parent(
                    leaf(("a".to_string(), RetentionFlags::EPHEMERAL)),
                    leaf(("b".to_string(), RetentionFlags::EPHEMERAL)),
                ),
                leaf(("cd".to_string(), RetentionFlags::EPHEMERAL)),
            ),
        };

        // Right child is a leaf at level 1 (pruned subtree); can't extract frontier
        assert_matches!(t.frontier(), Err(FrontierError::TreeIncomplete { .. }));
    }

    #[test]
    fn frontier_nonzero_index_shard() {
        // A shard at index 1 (positions 4-7): the absolute position has bits
        // above the shard level, so NonEmptyFrontier::from_parts will fail.
        let t: LocatedPrunableTree<String> = LocatedTree {
            root_addr: Address::from_parts(2.into(), 1),
            root: parent(
                parent(
                    leaf(("a".to_string(), RetentionFlags::EPHEMERAL)),
                    leaf(("b".to_string(), RetentionFlags::EPHEMERAL)),
                ),
                nil(),
            ),
        };

        // Position 5 (binary 101) needs 2 ommers, but we only have 1 within the shard
        // (level 0 ommer "a"). The bit at level 2 is set in position 5, requiring an
        // ommer we don't have. from_parts rejects this.
        assert_matches!(t.frontier(), Err(FrontierError::PositionMismatch { .. }));
    }

    #[test]
    fn frontier_roundtrip_via_insert() {
        use incrementalmerkletree::Retention;

        // Build a frontier, insert it into an empty tree, then extract it back
        let frontier = NonEmptyFrontier::from_parts(
            Position::from(5),
            "f".to_string(),
            vec!["e".to_string(), "abcd".to_string()],
        )
        .unwrap();

        let empty_tree: LocatedPrunableTree<String> = LocatedTree {
            root_addr: Address::from_parts(3.into(), 0),
            root: nil(),
        };

        let (filled_tree, _) = empty_tree
            .insert_frontier_nodes(frontier.clone(), &Retention::<()>::Ephemeral)
            .unwrap();

        assert_eq!(filled_tree.frontier(), Ok(Some(frontier)));
    }

    #[test]
    fn clear_flags_across_a_folded_leaf() {
        // A subtree pruned to a single annotated leaf (positions 0..4 folded into one
        // level-2 leaf carrying the rightmost position's checkpoint) must not panic when
        // `clear_flags` is asked to clear several positions that all fall inside it. The
        // already-pruned positions clear as no-ops; the live checkpoint flag drops.
        let root_addr = Address::from_parts(Level::from(3), 0);
        let folded = leaf(("abcd".to_string(), RetentionFlags::CHECKPOINT));
        let tree = LocatedTree::from_parts(root_addr, parent(folded, nil())).unwrap();

        assert_eq!(
            tree.flag_positions(),
            BTreeMap::from([(Position::from(3), RetentionFlags::CHECKPOINT)]),
        );

        let to_clear = BTreeMap::from([
            (Position::from(1), RetentionFlags::MARKED),
            (Position::from(3), RetentionFlags::CHECKPOINT),
        ]);
        let cleared = tree.clear_flags(to_clear);

        assert_eq!(cleared.max_position(), tree.max_position());
        assert!(cleared.flag_positions().is_empty());
    }

    fn str_leaf(v: &str, flags: RetentionFlags) -> PrunableTree<String> {
        leaf((v.to_string(), flags))
    }

    fn annotated(
        ann: &str,
        left: PrunableTree<String>,
        right: PrunableTree<String>,
    ) -> PrunableTree<String> {
        Tree::parent(Some(Arc::new(ann.to_string())), left, right)
    }

    #[test]
    fn merge_checked_verifies_leaf_claim_on_completion() {
        let addr = Address::from_parts(Level::from(2), 0);
        let incomplete: PrunableTree<String> = parent(
            parent(
                str_leaf("a", RetentionFlags::EPHEMERAL),
                str_leaf("b", RetentionFlags::EPHEMERAL),
            ),
            nil(),
        );
        let completion: PrunableTree<String> = parent(
            nil(),
            parent(
                str_leaf("c", RetentionFlags::EPHEMERAL),
                str_leaf("d", RetentionFlags::EPHEMERAL),
            ),
        );

        // A claim that disagrees with the leaves is detected when the leaves complete.
        let claimed = incomplete
            .clone()
            .merge_checked(addr, str_leaf("XXXX", RetentionFlags::EPHEMERAL))
            .unwrap();
        assert_eq!(
            claimed.merge_checked(addr, completion.clone()),
            Err(MergeError::Conflict(addr))
        );

        // A claim that agrees with the leaves is accepted.
        let claimed = incomplete
            .merge_checked(addr, str_leaf("abcd", RetentionFlags::EPHEMERAL))
            .unwrap();
        let completed = claimed.merge_checked(addr, completion).unwrap();
        assert_eq!(
            completed.root_hash(addr, Position::from(4)),
            Ok("abcd".to_string())
        );
    }

    #[test]
    fn insert_subtree_verifies_replaced_leaf() {
        let root_addr = Address::from_parts(Level::from(2), 0);
        let existing: LocatedPrunableTree<String> = LocatedTree::from_parts(
            root_addr,
            parent(str_leaf("HH", RetentionFlags::EPHEMERAL), nil()),
        )
        .unwrap();
        let incoming = |l: &str, r: &str| {
            LocatedTree::from_parts(
                Address::from_parts(Level::from(1), 0),
                parent(
                    str_leaf(l, RetentionFlags::EPHEMERAL),
                    str_leaf(r, RetentionFlags::MARKED),
                ),
            )
            .unwrap()
        };

        assert_eq!(
            existing.insert_subtree(incoming("a", "b"), true),
            Err(InsertionError::Conflict(Address::from_parts(
                Level::from(1),
                0
            )))
        );

        let (result, incomplete) = existing.insert_subtree(incoming("H", "H"), true).unwrap();
        assert!(incomplete.is_empty());
        assert_eq!(result.root_hash(Position::from(2)), Ok("HH__".to_string()));
        assert_eq!(
            result.marked_positions(),
            BTreeSet::from([Position::from(1)])
        );
    }

    /// Inserts leaves `a`, `b`, `c` and `d` one at a time under a pruned leaf at level 2.
    fn fill_under_leaf(
        claim: &str,
        flags: RetentionFlags,
    ) -> Result<LocatedPrunableTree<String>, InsertionError> {
        let root_addr = Address::from_parts(Level::from(2), 0);
        ["a", "b", "c", "d"].iter().enumerate().try_fold(
            LocatedTree::from_parts(root_addr, str_leaf(claim, RetentionFlags::EPHEMERAL)).unwrap(),
            |tree, (i, v)| {
                let incoming = LocatedTree::from_parts(
                    Address::from_parts(Level::from(0), i as u64),
                    str_leaf(v, flags),
                )
                .unwrap();
                tree.insert_subtree(incoming, flags.is_marked())
                    .map(|(tree, _)| tree)
            },
        )
    }

    #[test]
    fn insert_subtree_verifies_descended_leaf_with_ephemeral_children() {
        assert_eq!(
            fill_under_leaf("HHHH", RetentionFlags::EPHEMERAL),
            Err(InsertionError::Conflict(Address::from_parts(
                Level::from(2),
                0
            )))
        );

        let tree = fill_under_leaf("abcd", RetentionFlags::EPHEMERAL).unwrap();
        assert_eq!(tree.root(), &str_leaf("abcd", RetentionFlags::EPHEMERAL));
    }

    #[test]
    fn insert_subtree_verifies_descended_leaf_with_marked_children() {
        assert_eq!(
            fill_under_leaf("HHHH", RetentionFlags::MARKED),
            Err(InsertionError::Conflict(Address::from_parts(
                Level::from(2),
                0
            )))
        );

        let tree = fill_under_leaf("abcd", RetentionFlags::MARKED).unwrap();
        assert_eq!(
            tree.root(),
            &annotated(
                "abcd",
                parent(
                    str_leaf("a", RetentionFlags::MARKED),
                    str_leaf("b", RetentionFlags::MARKED)
                ),
                parent(
                    str_leaf("c", RetentionFlags::MARKED),
                    str_leaf("d", RetentionFlags::MARKED)
                ),
            )
        );
    }

    #[test]
    fn insert_subtree_verifies_annotation_completed_by_merge() {
        // The annotated root is completed by a merge at a lower address.
        let root_addr = Address::from_parts(Level::from(2), 0);
        let tree: LocatedPrunableTree<String> = LocatedTree::from_parts(
            root_addr,
            annotated(
                "HHHH",
                parent(
                    str_leaf("a", RetentionFlags::MARKED),
                    str_leaf("b", RetentionFlags::MARKED),
                ),
                parent(str_leaf("c", RetentionFlags::MARKED), nil()),
            ),
        )
        .unwrap();
        let incoming = LocatedTree::from_parts(
            Address::from_parts(Level::from(1), 1),
            parent(nil(), str_leaf("d", RetentionFlags::MARKED)),
        )
        .unwrap();
        assert_eq!(
            tree.insert_subtree(incoming, true),
            Err(InsertionError::Conflict(root_addr))
        );
    }

    proptest! {
        #[test]
        fn clear_flags(
            root in arb_prunable_tree(arb_char_str(), 8, 2^6)
        ) {
            let root_addr = Address::from_parts(Level::from(7), 0);
            let tree = LocatedTree::from_parts(root_addr, root).unwrap();

            let (to_clear, to_retain) = tree.flag_positions().into_iter().enumerate().fold(
                (BTreeMap::new(), BTreeMap::new()),
                |(mut to_clear, mut to_retain), (i, (pos, flags))| {
                    if i % 2 == 0 {
                        to_clear.insert(pos, flags);
                    } else {
                        to_retain.insert(pos, flags);
                    }
                    (to_clear, to_retain)
                }
            );

            let pre_clearing_max_position = tree.max_position();
            let cleared = tree.clear_flags(to_clear);

            // Clearing flags should not modify the max position of leaves represented
            // in the shard.
            assert!(cleared.max_position() == pre_clearing_max_position);
            assert_eq!(to_retain, cleared.flag_positions());
        }
    }

    /// Tests of where `PrunableTree::merge_checked` reports a conflict, and of how many times
    /// it calls `Hashable::combine`.
    mod merge_hashing {
        use std::cell::Cell;
        use std::sync::Arc;

        use incrementalmerkletree::{Address, Hashable, Level};

        use crate::{
            prunable::{MergeError, PrunableTree, RetentionFlags},
            tree::tests::{leaf, nil, parent},
        };

        std::thread_local! {
            /// The number of calls to `CountingNode::combine` that the current thread has made.
            static COMBINE_CALLS: Cell<u64> = const { Cell::new(0) };
        }

        /// A node whose `combine` counts its calls.
        #[derive(Clone, Debug, PartialEq, Eq)]
        struct CountingNode(u64);

        impl Hashable for CountingNode {
            fn empty_leaf() -> Self {
                CountingNode(0)
            }

            fn combine(level: Level, a: &Self, b: &Self) -> Self {
                COMBINE_CALLS.with(|calls| calls.set(calls.get() + 1));
                CountingNode(
                    a.0.wrapping_mul(31)
                        .wrapping_add(b.0)
                        .wrapping_mul(31)
                        .wrapping_add(u64::from(u8::from(level))),
                )
            }
        }

        /// Returns the number of calls to `CountingNode::combine` that `operation` makes, and
        /// the result of `operation`.
        fn count_combine_calls<T>(operation: impl FnOnce() -> T) -> (u64, T) {
            let calls_before = COMBINE_CALLS.with(Cell::get);
            let result = operation();
            (COMBINE_CALLS.with(Cell::get) - calls_before, result)
        }

        /// Returns a complete tree of height 2 whose leaves are marked, so that the tree keeps
        /// its parent nodes. The values of the leaves are `first` and the three numbers after
        /// it.
        fn marked_subtree(first: u64) -> PrunableTree<CountingNode> {
            let marked = |value: u64| leaf((CountingNode(value), RetentionFlags::MARKED));
            parent(
                parent(marked(first), marked(first + 1)),
                parent(marked(first + 2), marked(first + 3)),
            )
        }

        #[test]
        fn merge_of_two_incomplete_parents_does_not_hash() {
            // The stored tree holds the leaves 0 to 3. The inserted tree holds the leaves 4 to
            // 7. Neither tree has a root that can be computed, so no root can be compared.
            let stored = parent(marked_subtree(0), nil());
            let inserted = parent(nil(), marked_subtree(4));
            let root_addr = Address::from_parts(Level::from(3), 0);

            let (combine_calls, merged) =
                count_combine_calls(|| stored.merge_checked(root_addr, inserted));

            assert_eq!(
                merged.expect("the trees do not conflict"),
                parent(marked_subtree(0), marked_subtree(4))
            );
            assert_eq!(combine_calls, 0);
        }

        #[test]
        fn merge_of_a_leaf_with_an_incomplete_parent_does_not_hash() {
            // The stored tree is one leaf that holds the root of a subtree. The inserted tree
            // holds only the leaves 0 to 3 of that subtree, so its root cannot be computed and
            // cannot be compared with the stored root.
            let stored_root = CountingNode(1234);
            let stored = leaf((stored_root.clone(), RetentionFlags::EPHEMERAL));
            let inserted = parent(marked_subtree(0), nil());
            let root_addr = Address::from_parts(Level::from(3), 0);

            let (combine_calls, merged) =
                count_combine_calls(|| stored.merge_checked(root_addr, inserted.clone()));

            assert_eq!(
                merged.expect("the trees do not conflict"),
                inserted.reannotate_root(Some(Arc::new(stored_root)))
            );
            assert_eq!(combine_calls, 0);
        }

        /// Returns the root of `tree`, whose root node is at `root_addr`.
        fn root_of(tree: &PrunableTree<CountingNode>, root_addr: Address) -> CountingNode {
            tree.root_hash(root_addr, root_addr.position_range_end())
                .expect("the tree is complete")
        }

        #[test]
        fn merge_of_two_complete_parents_does_not_hash() {
            // Both trees hold the leaves 0 to 3, and neither holds a stored root. The merge
            // compares the leaves, so it has no root to compute.
            let root_addr = Address::from_parts(Level::from(2), 0);

            let (combine_calls, merged) = count_combine_calls(|| {
                marked_subtree(0).merge_checked(root_addr, marked_subtree(0))
            });

            assert_eq!(merged, Ok(marked_subtree(0)));
            assert_eq!(combine_calls, 0);
        }

        #[test]
        fn merge_of_two_complete_parents_reports_the_leaf_that_differs() {
            // Both trees hold the leaves 0 to 3. The second tree has another value for its
            // last leaf.
            let root_addr = Address::from_parts(Level::from(2), 0);
            let stored = marked_subtree(0);
            let conflicting = {
                let marked = |value: u64| leaf((CountingNode(value), RetentionFlags::MARKED));
                parent(parent(marked(0), marked(1)), parent(marked(2), marked(99)))
            };

            let (combine_calls, merged) =
                count_combine_calls(|| stored.merge_checked(root_addr, conflicting));

            assert_eq!(
                merged,
                Err(MergeError::Conflict(Address::from_parts(Level::from(0), 3)))
            );
            assert_eq!(combine_calls, 0);
        }

        #[test]
        fn merge_checks_a_stored_root_with_one_hash_for_each_parent() {
            // The stored tree holds the root of the leaves 0 to 7, and the leaves 0 to 3. The
            // inserted tree holds the leaves 0 to 7. The merged tree is complete, so the stored
            // root is compared with the root of the merged children. The merged tree has 7
            // parent nodes.
            let root_addr = Address::from_parts(Level::from(3), 0);
            let inserted = parent(marked_subtree(0), marked_subtree(4));
            let root = Arc::new(root_of(&inserted, root_addr));
            let stored = parent(marked_subtree(0), nil()).reannotate_root(Some(root.clone()));

            let (combine_calls, merged) =
                count_combine_calls(|| stored.merge_checked(root_addr, inserted.clone()));

            assert_eq!(merged, Ok(inserted.reannotate_root(Some(root))));
            assert_eq!(combine_calls, 7);
        }

        #[test]
        fn merge_of_two_parents_with_different_stored_roots_reports_a_conflict() {
            // Each tree holds a stored root and the leaves 0 to 3 of 8 leaves, so neither
            // stored root can be compared with a root that is computed from leaves.
            let root_addr = Address::from_parts(Level::from(3), 0);
            let with_stored_root = |value: u64| {
                parent(marked_subtree(0), nil())
                    .reannotate_root(Some(Arc::new(CountingNode(value))))
            };

            let (combine_calls, merged) = count_combine_calls(|| {
                with_stored_root(1).merge_checked(root_addr, with_stored_root(2))
            });

            assert_eq!(merged, Err(MergeError::Conflict(root_addr)));
            assert_eq!(combine_calls, 0);
        }

        /// Returns a complete tree that holds the leaves 0 to 3, and a stored root that is not
        /// the root of those leaves.
        fn subtree_with_wrong_stored_root(root_addr: Address) -> PrunableTree<CountingNode> {
            let wrong_root = CountingNode(root_of(&marked_subtree(0), root_addr).0 ^ 1);
            marked_subtree(0).reannotate_root(Some(Arc::new(wrong_root)))
        }

        #[test]
        fn merge_with_a_complete_parent_reports_a_stored_root_that_differs_from_its_children() {
            let root_addr = Address::from_parts(Level::from(2), 0);
            let stored = subtree_with_wrong_stored_root(root_addr);

            assert_eq!(
                stored.merge_checked(root_addr, marked_subtree(0)),
                Err(MergeError::Conflict(root_addr))
            );
        }

        #[test]
        fn merge_with_an_incomplete_parent_reports_a_stored_root_that_differs_from_its_children() {
            // The inserted tree holds only the leaf 0, so its root cannot be computed.
            let root_addr = Address::from_parts(Level::from(2), 0);
            let stored = subtree_with_wrong_stored_root(root_addr);
            let inserted = parent(
                parent(leaf((CountingNode(0), RetentionFlags::MARKED)), nil()),
                nil(),
            );

            assert_eq!(
                stored.merge_checked(root_addr, inserted),
                Err(MergeError::Conflict(root_addr))
            );
        }
    }

    /// Tests of `PrunableTree::merge_checked` on trees that each hold a part of one sequence of
    /// leaves. Such a tree is called a view of the leaves.
    mod merge_of_views {
        use std::sync::Arc;

        use incrementalmerkletree::{Address, Level, Position};
        use proptest::prelude::*;

        use crate::{
            prunable::{MergeError, PrunableTree, RetentionFlags},
            testing::{arb_char_str, arb_retention_flags},
            tree::{Node, Tree},
        };

        /// The height of the trees of these tests.
        const HEIGHT: u8 = 4;

        /// The address of the root of the trees of these tests.
        fn root_addr() -> Address {
            Address::from_parts(Level::from(HEIGHT), 0)
        }

        /// What a view holds at one node of the tree, and below it.
        #[derive(Clone, Debug)]
        enum Shape {
            /// The view holds nothing.
            Nil,
            /// The view holds the root of the node, in a leaf node with these flags.
            Root(RetentionFlags),
            /// The view holds a parent node, which stores its root if `stored_root` is true.
            Parent {
                stored_root: bool,
                left: Box<Shape>,
                right: Box<Shape>,
            },
        }

        fn arb_shape() -> impl Strategy<Value = Shape> {
            let leaf = prop_oneof![
                1 => Just(Shape::Nil),
                3 => arb_retention_flags().prop_map(Shape::Root),
            ];
            leaf.prop_recursive(u32::from(HEIGHT), 32, 2, |inner| {
                (proptest::bool::weighted(0.25), inner.clone(), inner).prop_map(
                    |(stored_root, left, right)| Shape::Parent {
                        stored_root,
                        left: Box::new(left),
                        right: Box::new(right),
                    },
                )
            })
        }

        /// Returns a strategy for the leaves of a tree of height `HEIGHT`.
        fn arb_leaves() -> impl Strategy<Value = Vec<String>> {
            proptest::collection::vec(arb_char_str(), 1 << HEIGHT)
        }

        /// Returns the root of the subtree of `leaves` at `level` whose first leaf is at index
        /// `start`. The `combine` of `String` joins its two arguments, so the root is the
        /// leaves in order.
        fn root(leaves: &[String], level: u8, start: usize) -> String {
            leaves[start..start + (1 << level)].concat()
        }

        /// Returns the view of `leaves` that `shape` describes.
        ///
        /// - Preconditions: `leaves` holds the leaves from `start` to `start + 2^level`.
        /// - Inputs: `shape` describes the view at the node at `level` whose first leaf is at
        ///   index `start`, and below that node.
        /// - Outputs: a tree in which each leaf node and each stored root holds the root of its
        ///   subtree of `leaves`. A parent node at level 0 becomes a leaf node.
        /// - Side effects: none.
        fn view(shape: &Shape, leaves: &[String], level: u8, start: usize) -> PrunableTree<String> {
            match (shape, level.checked_sub(1)) {
                (Shape::Nil, _) => Tree::empty(),
                (Shape::Root(flags), _) => Tree::leaf((root(leaves, level, start), *flags)),
                (Shape::Parent { .. }, None) => {
                    Tree::leaf((root(leaves, level, start), RetentionFlags::EPHEMERAL))
                }
                (
                    Shape::Parent {
                        stored_root,
                        left,
                        right,
                    },
                    Some(child_level),
                ) => {
                    let left = view(left, leaves, child_level, start);
                    let right = view(right, leaves, child_level, start + (1 << child_level));
                    let ann = stored_root.then(|| Arc::new(root(leaves, level, start)));
                    if ann.is_none() && left.is_nil() && right.is_nil() {
                        Tree::empty()
                    } else {
                        Tree::parent(ann, left, right)
                    }
                }
            }
        }

        /// Merges two trees as `PrunableTree::merge_checked` did when it compared the roots of
        /// two parent nodes before it merged their children.
        ///
        /// - Preconditions: `addr` is the address of the root of `t0` and of `t1`.
        /// - Inputs: the two trees to merge.
        /// - Outputs: the merged tree. If the roots of two parent nodes can both be computed
        ///   and differ, the error holds the address of those nodes, and the nodes below them
        ///   are not compared.
        /// - Side effects: none.
        fn merge_comparing_roots(
            addr: Address,
            t0: PrunableTree<String>,
            t1: PrunableTree<String>,
        ) -> Result<PrunableTree<String>, MergeError> {
            let no_default_fill = addr.position_range_end();
            match (t0, t1) {
                (Tree(Node::Nil), other) | (other, Tree(Node::Nil)) => Ok(other),
                (Tree(Node::Leaf { value: vl }), Tree(Node::Leaf { value: vr })) => {
                    if vl.0 == vr.0 {
                        Ok(Tree::leaf((vl.0, vl.1 | vr.1)))
                    } else {
                        Err(MergeError::Conflict(addr))
                    }
                }
                (Tree(Node::Leaf { value }), parent @ Tree(Node::Parent { .. }))
                | (parent @ Tree(Node::Parent { .. }), Tree(Node::Leaf { value })) => {
                    let parent_hash = parent
                        .has_computable_root()
                        .then(|| parent.root_hash(addr, no_default_fill).ok())
                        .flatten();
                    if parent_hash.iter().all(|r| r == &value.0) {
                        Ok(parent.reannotate_root(Some(Arc::new(value.0))))
                    } else {
                        Err(MergeError::Conflict(addr))
                    }
                }
                (lparent, rparent) => {
                    let both_complete =
                        lparent.has_computable_root() && rparent.has_computable_root();
                    let lroot = both_complete
                        .then(|| lparent.root_hash(addr, no_default_fill).ok())
                        .flatten();
                    let rroot = both_complete
                        .then(|| rparent.root_hash(addr, no_default_fill).ok())
                        .flatten();
                    if lroot.iter().zip(&rroot).all(|(l, r)| l == r) {
                        if let (
                            Tree(Node::Parent {
                                ann: lann,
                                left: ll,
                                right: lr,
                            }),
                            Tree(Node::Parent {
                                ann: rann,
                                left: rl,
                                right: rr,
                            }),
                        ) = (lparent, rparent)
                        {
                            let (l_addr, r_addr) =
                                addr.children().ok_or(MergeError::TreeMalformed(addr))?;
                            let ann = lann.or(rann);
                            let verified = ann.is_none()
                                || (ll.has_computable_root() && lr.has_computable_root())
                                || (rl.has_computable_root() && rr.has_computable_root());
                            let new_left = merge_comparing_roots(
                                l_addr,
                                ll.as_ref().clone(),
                                rl.as_ref().clone(),
                            )?;
                            let new_right = merge_comparing_roots(
                                r_addr,
                                lr.as_ref().clone(),
                                rr.as_ref().clone(),
                            )?;
                            if !verified {
                                PrunableTree::check_annotation(addr, &ann, &new_left, &new_right)?;
                            }
                            Ok(Tree::unite(addr.level() - 1, ann, new_left, new_right))
                        } else {
                            unreachable!()
                        }
                    } else {
                        Err(MergeError::Conflict(addr))
                    }
                }
            }
        }

        proptest! {
            #[test]
            fn two_views_of_the_same_leaves_merge_without_conflict(
                leaves in arb_leaves(),
                a in arb_shape(),
                b in arb_shape(),
            ) {
                let a = view(&a, &leaves, HEIGHT, 0);
                let b = view(&b, &leaves, HEIGHT, 0);

                prop_assert!(a.merge_checked(root_addr(), b).is_ok());
            }

            #[test]
            fn merge_does_not_depend_on_the_order_of_its_arguments(
                leaves in arb_leaves(),
                changed in proptest::option::of((0..(1usize << HEIGHT), arb_char_str())),
                a in arb_shape(),
                b in arb_shape(),
            ) {
                let mut other_leaves = leaves.clone();
                if let Some((index, leaf)) = changed {
                    other_leaves[index] = leaf;
                }
                let a = view(&a, &leaves, HEIGHT, 0);
                let b = view(&b, &other_leaves, HEIGHT, 0);

                prop_assert_eq!(
                    a.clone().merge_checked(root_addr(), b.clone()),
                    b.merge_checked(root_addr(), a)
                );
            }

            #[test]
            fn merge_matches_the_merge_that_compares_roots(
                leaves in arb_leaves(),
                (index, leaf) in (0..(1usize << HEIGHT), arb_char_str()),
                a in arb_shape(),
                b in arb_shape(),
            ) {
                // The second view is a view of leaves that differ from the first in at most
                // one leaf, so the two views can conflict only above that leaf.
                let mut other_leaves = leaves.clone();
                other_leaves[index] = leaf;
                let a = view(&a, &leaves, HEIGHT, 0);
                let b = view(&b, &other_leaves, HEIGHT, 0);

                let expected = merge_comparing_roots(root_addr(), a.clone(), b.clone());
                let merged = a.merge_checked(root_addr(), b);

                match (expected, merged) {
                    (Ok(expected), Ok(merged)) => prop_assert_eq!(expected, merged),
                    (
                        Err(MergeError::Conflict(expected)),
                        Err(MergeError::Conflict(reported)),
                    ) => {
                        // The conflict is reported at the node that the other merge reports,
                        // or below it, and above the leaf that differs.
                        prop_assert!(expected.contains(&reported));
                        let position = Position::from(u64::try_from(index).unwrap());
                        prop_assert!(reported.position_range().contains(&position));
                    }
                    (expected, merged) => {
                        prop_assert!(false, "expected {:?}, merged {:?}", expected, merged)
                    }
                }
            }
        }
    }

    /// Tests of how `LocatedPrunableTree::clear_flags` hashes the leaves that it merges.
    mod clear_flags_hashing {
        use std::collections::BTreeMap;
        use std::sync::Arc;

        use incrementalmerkletree::{
            frontier::testing::arb_test_node, Address, Hashable, Level, Marking, Position,
            Retention,
        };
        use proptest::prelude::*;
        use tracing::trace;

        use crate::{
            testing::arb_prunable_tree,
            tests::{take_batch_only_calls, BatchOnly},
            tree::{tests::leaf, LocatedTree, Node, Tree},
            LocatedPrunableTree, PrunableTree, RetentionFlags,
        };

        /// Clears flags as `LocatedPrunableTree::clear_flags` does, but hashes one pair at a
        /// time with `Hashable::combine`.
        ///
        /// - Preconditions: none.
        /// - Inputs: `tree` is the tree to clear flags in. `to_clear` maps each position to the
        ///   retention flags to clear at that position.
        /// - Outputs: the tree that `tree.clear_flags(to_clear)` must return.
        /// - Side effects: none.
        fn clear_flags_one_pair_at_a_time<H>(
            tree: &LocatedPrunableTree<H>,
            to_clear: BTreeMap<Position, RetentionFlags>,
        ) -> LocatedPrunableTree<H>
        where
            H: Hashable + Clone + PartialEq,
        {
            /// Pre-condition: `root_addr` must be the address of `root`.
            fn go<H>(
                to_clear: &[(Position, RetentionFlags)],
                root_addr: Address,
                root: &PrunableTree<H>,
            ) -> PrunableTree<H>
            where
                H: Hashable + Clone + PartialEq,
            {
                if to_clear.is_empty() {
                    root.clone()
                } else {
                    match &root.0 {
                        Node::Parent { ann, left, right } => {
                            let (l_addr, r_addr) = root_addr
                                .children()
                                .expect("has children because we checked `root` is a parent");

                            let p =
                                to_clear.partition_point(|(p, _)| p < &l_addr.position_range_end());
                            trace!(
                                "Tree::unite at {:?}, partitioned: {:?} {:?}",
                                root_addr,
                                &to_clear[0..p],
                                &to_clear[p..],
                            );
                            Tree::unite(
                                l_addr.level(),
                                ann.clone(),
                                go(&to_clear[0..p], l_addr, left),
                                go(&to_clear[p..], r_addr, right),
                            )
                        }
                        Node::Leaf { value: (h, r) } => {
                            let cleared = to_clear
                                .iter()
                                .fold(RetentionFlags::empty(), |acc, (_, flags)| acc | *flags);
                            Tree::leaf((h.clone(), *r & !cleared))
                        }
                        Node::Nil => Tree::empty(),
                    }
                }
            }

            let to_clear = to_clear.into_iter().collect::<Vec<_>>();
            LocatedTree {
                root_addr: tree.root_addr,
                root: go(&to_clear, tree.root_addr, &tree.root),
            }
        }

        /// Returns a strategy for the flags to clear at up to 24 positions below 128.
        fn arb_flags_to_clear() -> impl Strategy<Value = BTreeMap<Position, RetentionFlags>> {
            let arb_flags = proptest::sample::select(vec![
                RetentionFlags::CHECKPOINT,
                RetentionFlags::MARKED,
                RetentionFlags::REFERENCE,
                RetentionFlags::CHECKPOINT | RetentionFlags::MARKED,
                RetentionFlags::CHECKPOINT | RetentionFlags::REFERENCE,
            ]);
            proptest::collection::btree_map((0u64..128).prop_map(Position::from), arb_flags, 0..24)
        }

        /// Returns the flags to clear for one test case.
        ///
        /// - Preconditions: none.
        /// - Inputs: `tree` is the tree of the test case. `extra` holds flags to clear at
        ///   arbitrary positions. `clear_each_flag` selects whether to also clear each flag that
        ///   `tree` holds.
        /// - Outputs: `extra`, and each flag of `tree` if `clear_each_flag` is `true`.
        /// - Side effects: none.
        fn flags_to_clear<H>(
            tree: &LocatedPrunableTree<H>,
            mut extra: BTreeMap<Position, RetentionFlags>,
            clear_each_flag: bool,
        ) -> BTreeMap<Position, RetentionFlags>
        where
            H: Hashable + Clone + PartialEq,
        {
            if clear_each_flag {
                for (position, flags) in tree.flag_positions() {
                    *extra.entry(position).or_insert(RetentionFlags::empty()) |= flags;
                }
            }
            extra
        }

        #[test]
        fn clear_flags_keeps_an_annotated_parent_of_two_empty_trees() {
            // The parent of the positions 0 and 1 holds a root, and its children are pruned.
            let root_addr = Address::from_parts(Level::from(2), 0);
            let annotated: PrunableTree<String> = Tree::parent(
                Some(Arc::new("ab".to_string())),
                Tree::empty(),
                Tree::empty(),
            );
            let tree = LocatedTree::from_parts(
                root_addr,
                Tree::parent(
                    None,
                    annotated.clone(),
                    leaf(("cd".to_string(), RetentionFlags::CHECKPOINT)),
                ),
            )
            .unwrap();

            let cleared = tree.clear_flags(BTreeMap::from([
                (Position::from(0), RetentionFlags::CHECKPOINT),
                (Position::from(3), RetentionFlags::CHECKPOINT),
            ]));

            assert_eq!(
                cleared,
                LocatedTree::from_parts(
                    root_addr,
                    Tree::parent(
                        None,
                        annotated,
                        leaf(("cd".to_string(), RetentionFlags::EPHEMERAL)),
                    ),
                )
                .unwrap()
            );
        }

        #[test]
        fn clear_flags_hashes_each_level_with_one_call_to_combine_pairs() {
            let checkpoint = |id| Retention::Checkpoint {
                id,
                marking: Marking::None,
            };
            let node = |position: u64| BatchOnly(position.to_string());
            // The checkpoint at position 2 is at a left child, so the leaves 2 and 3 are kept.
            // The checkpoint at position 5 moves to the leaf that replaces the leaves 4 and 5.
            // That leaf is a left child, so it is not merged with the leaves 6 and 7.
            let leaves = [
                (node(0), Retention::Ephemeral),
                (node(1), Retention::Ephemeral),
                (node(2), checkpoint(0)),
                (node(3), Retention::Ephemeral),
                (node(4), Retention::Ephemeral),
                (node(5), checkpoint(1)),
                (node(6), Retention::Ephemeral),
                (node(7), Retention::Ephemeral),
            ];
            let tree = LocatedPrunableTree::from_leaves(Position::from(0), Level::from(3), &leaves)
                .expect("there are leaves, and their positions are small")
                .subtree;
            assert_eq!(take_batch_only_calls(), vec![(Level::from(0), 3)]);

            // `BatchOnly::combine` panics, so this call fails if it hashes one pair at a time.
            let cleared = tree.clear_flags(BTreeMap::from([
                (Position::from(2), RetentionFlags::CHECKPOINT),
                (Position::from(5), RetentionFlags::CHECKPOINT),
            ]));

            assert_eq!(
                take_batch_only_calls(),
                vec![
                    (Level::from(0), 1),
                    (Level::from(1), 2),
                    (Level::from(2), 1)
                ]
            );
            assert_eq!(
                cleared,
                LocatedTree {
                    root_addr: Address::from_parts(Level::from(3), 0),
                    root: leaf((
                        BatchOnly("2(1(0(01)0(23))1(0(45)0(67)))".to_string()),
                        RetentionFlags::EPHEMERAL
                    )),
                }
            );
        }

        proptest! {
            #[test]
            fn clear_flags_matches_clearing_one_pair_at_a_time(
                root in arb_prunable_tree(arb_test_node(), 8, 64),
                extra in arb_flags_to_clear(),
                clear_each_flag in any::<bool>(),
            ) {
                let root_addr = Address::from_parts(Level::from(7), 0);
                let tree = LocatedTree::from_parts(root_addr, root).unwrap();
                let to_clear = flags_to_clear(&tree, extra, clear_each_flag);

                let expected = clear_flags_one_pair_at_a_time(&tree, to_clear.clone());
                prop_assert_eq!(tree.clear_flags(to_clear), expected);
            }

            #[test]
            fn clear_flags_calls_combine_pairs_at_most_once_for_each_level(
                root in arb_prunable_tree("[a-z]".prop_map(BatchOnly), 8, 64),
                extra in arb_flags_to_clear(),
                clear_each_flag in any::<bool>(),
            ) {
                let root_addr = Address::from_parts(Level::from(7), 0);
                let tree = LocatedTree::from_parts(root_addr, root).unwrap();
                let to_clear = flags_to_clear(&tree, extra, clear_each_flag);

                take_batch_only_calls();
                // `BatchOnly::combine` panics, so this call fails if it hashes one pair at a
                // time.
                let _ = tree.clear_flags(to_clear);

                let levels: Vec<u8> = take_batch_only_calls()
                    .into_iter()
                    .map(|(level, _)| u8::from(level))
                    .collect();
                prop_assert!(
                    levels.windows(2).all(|pair| pair[0] < pair[1]),
                    "levels: {:?}",
                    levels
                );
            }
        }
    }
}
