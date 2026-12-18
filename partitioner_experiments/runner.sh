echo "Running FEW qpus"
echo ================
uv run --env-file .env partitioner_experiments/main_few_qpus.py
uv run partitioner_experiments/plot_few_qpus.py
echo ================
echo "Running MANY qpus"
echo ================
uv run --env-file .env partitioner_experiments/main_many_qpus.py
uv run partitioner_experiments/plot_many_qpus.py
echo ================
echo "Done"