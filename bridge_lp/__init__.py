"""OpenDialogue step 20000 inference API."""
__all__ = ['BridgeLPRenderer']


def __getattr__(name):
    if name == 'BridgeLPRenderer':
        from .renderer import BridgeLPRenderer
        return BridgeLPRenderer
    raise AttributeError(name)
