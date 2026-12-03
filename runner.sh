echo "Running FEW qpus"
echo ================
uv run --env-file .env main_few_qpus.py
uv run plot_few_qpus.py
echo ================
echo "Running MANY qpus"
echo ================
uv run --env-file .env main_many_qpus.py
uv run plot_many_qpus.py
echo ================
echo "Done"