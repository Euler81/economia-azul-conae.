"""Configuración de pytest a nivel raíz.

Garantiza que la raíz del repo quede en ``sys.path`` para que ``tests/*``
puedan ``import src...`` (complementa ``pythonpath = .`` de ``pytest.ini``).
"""

