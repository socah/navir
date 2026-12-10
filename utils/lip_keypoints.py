class LipKeypoints():
    BASIC_20 = (61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146)
    U4 = (61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291)
    U3 = (76, 184, 74, 73, 72, 11, 302, 303, 304, 408, 306)
    U2 = (62, 183, 42, 41, 38, 12, 268, 271, 272, 407, 292)
    U1 = (78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308)

    L1 = (78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308)
    L2 = (62, 96, 89, 179, 86, 15, 316, 403, 319, 325, 292)
    L3 = (76, 77, 90, 180, 85, 16, 315, 404, 320, 307, 306)
    L4 = (61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291)

    GROUPS = {
        "basic_20": BASIC_20,
        "u4": U4,
        "u3": U3,
        "u2": U2,
        "u1": U1,
        "l1": L1,
        "l2": L2,
        "l3": L3,
        "l4": L4,
    }

    @classmethod
    def get(cls, name: str) -> tuple[int, ...]:
        return cls.GROUPS[name.lower()]

    @classmethod
    def as_dict(cls) -> dict[str, tuple[int, ...]]:
        return dict(cls.GROUPS)

    @classmethod
    def all_unique(cls) -> tuple[int, ...]:
        seen = []
        for pts in cls.GROUPS.values():
            for p in pts:
                if p not in seen:
                    seen.append(p)
        return tuple(seen)

    @classmethod
    def subset(cls, name: str) -> tuple[int, ...]:
        normalized_name = name.lower()
        if normalized_name == "all_80":
            return ALL_80
        if normalized_name == "basic_20":
            return BASIC_20
        return cls.get(normalized_name)

# Cached tuple of all unique keypoints to avoid recomputing via `all_unique()`.
ALL_UNIQUE: tuple[int, ...] = LipKeypoints.all_unique()
ALL_80: tuple[int, ...] = ALL_UNIQUE
BASIC_20: tuple[int, ...] = LipKeypoints.BASIC_20
ALL_80_INDEX: dict[int, int] = {point_id: index for index, point_id in enumerate(ALL_80)}