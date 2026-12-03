echo "Running FEW qpus NONCORE"
echo ================
uv run --env-file .env main_few_qpus_noncore.py
uv run plot_few_qpus_noncore.py
echo ================
echo "Running MANY qpus NONCORE"
echo ================
uv run --env-file .env main_many_qpus_noncore.py
uv run plot_many_qpus_noncore.py
echo ================
echo "Done"