"""Import-compatible names for the optional unpadded path in modeling_sdar."""

def _unsupported(*args, **kwargs):
    raise NotImplementedError("The AIME screen shim does not use padding helpers")


index_first_axis = pad_input = unpad_input = _unsupported
