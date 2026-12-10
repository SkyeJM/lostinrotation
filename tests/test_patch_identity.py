"""Patching a model with its own captured states must reproduce native logits. Built in milestone M2."""

import pytest

pytest.skip("the patch hook is built in milestone M2", allow_module_level=True)
