"""Generic commercial order, unified pricing, safe refund, and fulfillment engine.

Keep this package `__init__.py` free of eager imports so light prompt-path imports
(such as `commerce.gate`) do not pull SQLite, payment adapters, or crypto modules at import time.
"""
