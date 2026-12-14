# Script that Streamlit runs. Kept alone in its own folder because Streamlit puts the
# script's folder on sys.path, and nothing in here may shadow other module names.
from labseq.app import main

main()
