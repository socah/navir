from yaml import safe_load


def apply_recipe_overrides(recipe, overrides):
    """Apply typed key::path=value overrides to a nested recipe mapping."""
    for override in overrides:
        key_path, separator, raw_value = override.partition("=")
        keys = key_path.split("::")
        if not separator or not key_path or any(not key for key in keys):
            raise ValueError(
                f"Invalid recipe override {override!r}; expected "
                "<key1>::...::<keyn>=<value>"
            )

        target = recipe
        for index, key in enumerate(keys[:-1]):
            if key not in target:
                target[key] = {}
            elif not isinstance(target[key], dict):
                traversed = "::".join(keys[:index + 1])
                raise ValueError(
                    f"Cannot apply recipe override {override!r}: "
                    f"{traversed!r} is not a mapping"
                )
            target = target[key]
        target[keys[-1]] = safe_load(raw_value)

    return recipe
