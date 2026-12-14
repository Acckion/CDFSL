if [ "${_CDFSL_CONDA_LD_WAS_SET:-}" = "1" ]; then
    export LD_LIBRARY_PATH="${_CDFSL_CONDA_OLD_LD:-}"
elif [ "${_CDFSL_CONDA_LD_WAS_SET:-}" = "0" ]; then
    unset LD_LIBRARY_PATH
fi
unset _CDFSL_CONDA_LD_WAS_SET _CDFSL_CONDA_OLD_LD
