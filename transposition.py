class TranspositionTable:
    """
    Maps a position hash to a search result.

    Each entry remembers the depth it was searched to. A stored result
    is only reused for a search that needs the same depth or less:
    a depth-1 answer must never stand in for a depth-4 search.
    """

    def __init__(self):
        # key -> (depth, value)
        self.table = {}

    def lookup(self, key, depth=0):
        entry = self.table.get(key)

        if entry is None:
            return None

        stored_depth, value = entry

        if stored_depth >= depth:
            return value

        return None

    def store(self, key, value, depth=0):
        entry = self.table.get(key)

        # Never overwrite a deeper result with a shallower one.
        if entry is not None and entry[0] > depth:
            return

        self.table[key] = (depth, value)
