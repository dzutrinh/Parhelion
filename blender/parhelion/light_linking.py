"""Light and shadow linking: the per-object values Cycles reads from Blender's depsgraph light
linking cache (Object.light_linking runtime), which Python cannot read, computed from the
same settings by the same rules.

An emitter (a light, or any object that emits) names a receiver collection (light linking) and
a blocker collection (shadow linking). Every object such a collection reaches gets the link
state (Include or Exclude) of the collection's own entry that reaches it, the first level of
the hierarchy; an object reached several ways takes the last one (children before objects, in
order). Objects with the same Include/Exclude pattern over the emitters' collections share a
set number, 1 to 63 (0: not linked); an emitter lights (or is blocked by) the sets that
include its collection, or all sets when none does, less the sets that exclude it.

Cycles (blender/light_linking.cpp): an instance takes its instancer's receiver and blocker set
when that is not 0, else its object's; the memberships are the instanced object's own. The
world is never linked.
"""

ALL = (1 << 64) - 1
MAX_ID = 63              # light sets 1..63 (0 is the default set)
MAX_COLLECTIONS = 64     # emitter collections, one bit each


class _Linking:
    def __init__(self, attr):
        self.attr = attr          # "receiver_collection" or "blocker_collection"
        self.collection_bit = {}  # emitter collection (by name, library) -> bit, or 0 past the limit
        self.receiver = {}        # object key -> [include mask, exclude mask]
        self.set_of = {}          # object key -> set number
        self.membership = {}      # collection key -> (included sets, excluded sets)
        self.overflow = []

    def add_emitter(self, ob):
        ll = getattr(ob, "light_linking", None)
        coll = getattr(ll, self.attr, None) if ll is not None else None
        if coll is None:
            return
        key = _key(coll)
        if key in self.collection_bit:
            return
        n = len(self.collection_bit)
        bit = (1 << n) if n < MAX_COLLECTIONS else 0
        if not bit and n == MAX_COLLECTIONS:
            self.overflow.append(f"more than {MAX_COLLECTIONS} light linking collections")
        self.collection_bit[key] = bit
        if not bit:
            return

        def link(state, obj):
            m = self.receiver.setdefault(_key(obj), [0, 0])
            if state == "INCLUDE":
                m[0] |= bit
                m[1] &= ~bit
            else:
                m[1] |= bit
                m[0] &= ~bit

        def inner(state, c):
            for child in c.children:
                inner(state, child)
            for obj in c.objects:
                link(state, obj)

        # collection_children and collection_objects hold the link states, in the order of
        # children and objects (Python has no reference back from them).
        for cc, child in zip(coll.collection_children, coll.children):
            inner(cc.light_linking.link_state, child)
        for co, obj in zip(coll.collection_objects, coll.objects):
            link(co.light_linking.link_state, obj)

    def end_build(self):
        ids = {}
        inc_sets, exc_sets = {}, {}
        for okey, (inc, exc) in self.receiver.items():
            pattern = (inc, exc)
            if pattern not in ids:
                ids[pattern] = len(ids) + 1
                if ids[pattern] == MAX_ID + 1:
                    self.overflow.append(f"more than {MAX_ID + 1} light linking sets")
            sid = ids[pattern]
            if sid > MAX_ID:
                continue
            self.set_of[okey] = sid
            for ckey, bit in self.collection_bit.items():
                if bit & inc:
                    inc_sets[ckey] = inc_sets.get(ckey, 0) | (1 << sid)
                if bit & exc:
                    exc_sets[ckey] = exc_sets.get(ckey, 0) | (1 << sid)
        for ckey, bit in self.collection_bit.items():
            if bit:
                self.membership[ckey] = (inc_sets.get(ckey, 0), exc_sets.get(ckey, 0))

    def mask(self, ob):
        """The emitter's set membership (ALL when it is not linked)."""
        ll = getattr(ob, "light_linking", None)
        coll = getattr(ll, self.attr, None) if ll is not None else None
        if coll is None or _key(coll) not in self.membership:
            return ALL
        inc, exc = self.membership[_key(coll)]
        return (inc if inc else ALL) & ~exc & ALL

    def set_number(self, ob):
        return self.set_of.get(_key(ob), 0)


def _key(idb):
    idb = getattr(idb, "original", idb) or idb
    return (idb.name, idb.library.filepath if idb.library else "")


class LightLinking:
    """The scene's light and shadow linking, from the objects that may be emitters."""

    def __init__(self, objects):
        self.light = _Linking("receiver_collection")
        self.shadow = _Linking("blocker_collection")
        for ob in objects:
            self.light.add_emitter(ob)
            self.shadow.add_emitter(ob)
        self.light.end_build()
        self.shadow.end_build()
        self.used = bool(self.light.collection_bit or self.shadow.collection_bit)

    def warnings(self):
        return self.light.overflow + self.shadow.overflow

    def record(self, ob, parent=None):
        """[receiver set, blocker set, light membership lo, hi, shadow membership lo, hi] of an
        object (an instance of it under parent), or None when it is all defaults."""
        if not self.used:
            return None
        recv = self.light.set_number(parent) if parent is not None else 0
        recv = recv or self.light.set_number(ob)
        block = self.shadow.set_number(parent) if parent is not None else 0
        block = block or self.shadow.set_number(ob)
        lm, sm = self.light.mask(ob), self.shadow.mask(ob)
        if not recv and not block and lm == ALL and sm == ALL:
            return None
        return [recv, block, lm & 0xFFFFFFFF, lm >> 32, sm & 0xFFFFFFFF, sm >> 32]
