"""Scope legacy CUDA library paths out of the Bash virtualenv activation."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
activate = ROOT / '.venv/bin/activate'
source = activate.read_text()
marker = '# CDFSL CUDA library isolation'
restore_anchor = '    # reset old environment variables\n'
capture_anchor = 'deactivate nondestructive\n'
if marker not in source:
    if source.count(restore_anchor) != 1 or source.count(capture_anchor) != 1:
        raise RuntimeError('Unrecognized Bash activation template')
    restore = '''    # CDFSL CUDA library isolation
    if [ "${_CDFSL_LD_WAS_SET:-}" = "1" ]; then
        export LD_LIBRARY_PATH="${_CDFSL_OLD_LD:-}"
    elif [ "${_CDFSL_LD_WAS_SET:-}" = "0" ]; then
        unset LD_LIBRARY_PATH
    fi
    unset _CDFSL_LD_WAS_SET _CDFSL_OLD_LD
'''
    capture = '''
# CDFSL CUDA library isolation
if [ "${LD_LIBRARY_PATH+x}" = "x" ]; then
    _CDFSL_LD_WAS_SET=1
    _CDFSL_OLD_LD="$LD_LIBRARY_PATH"
else
    _CDFSL_LD_WAS_SET=0
fi
unset LD_LIBRARY_PATH
'''
    source = source.replace(restore_anchor, restore + restore_anchor)
    source = source.replace(capture_anchor, capture_anchor + capture)
    activate.write_text(source)
print(f'Bash activation configured: {activate}')
