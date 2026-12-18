echo "Running FEW qpus NONCORE"
echo ================
uv run --env-file .env partitioner_experiments/main_few_qpus_noncore.py
uv run partitioner_experiments/plot_few_qpus_noncore.py
echo ================
echo "Running MANY qpus NONCORE"
echo ================
uv run --env-file .env partitioner_experiments/main_many_qpus_noncore.py
uv run partitioner_experiments/plot_many_qpus_noncore.py
echo ================
echo "Done"