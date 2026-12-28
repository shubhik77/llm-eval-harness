PYTHON ?= python3
PYTHONPATH := src

.PHONY: test demo-rag demo-agent demo-json demo-regression serve clean

test:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m unittest discover -s tests -v

demo-rag:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m llm_eval.cli run --dataset datasets/rag_qa_golden.yaml --target simulated:baseline-v1 --suite rag --run-id rag-baseline
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m llm_eval.cli run --dataset datasets/rag_qa_golden.yaml --target simulated:improved-v2 --suite rag --run-id rag-candidate
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m llm_eval.cli compare --baseline rag-baseline --candidate rag-candidate
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m llm_eval.cli gate --baseline rag-baseline --candidate rag-candidate --policy configs/gate_policy.yaml --report-out reports/rag_pr_summary.md

demo-agent:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m llm_eval.cli run --dataset datasets/agent_tools_golden.yaml --target simulated:baseline-v1 --suite agent --run-id agent-baseline
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m llm_eval.cli run --dataset datasets/agent_tools_golden.yaml --target simulated:improved-v2 --suite agent --run-id agent-candidate
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m llm_eval.cli gate --baseline agent-baseline --candidate agent-candidate --policy configs/gate_policy.yaml --report-out reports/agent_report.html --format html

demo-json:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m llm_eval.cli run --dataset datasets/structured_extraction_golden.yaml --target simulated:baseline-v1 --suite json --run-id json-baseline
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m llm_eval.cli run --dataset datasets/structured_extraction_golden.yaml --target simulated:improved-v2 --suite json --run-id json-candidate
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m llm_eval.cli gate --baseline json-baseline --candidate json-candidate --policy configs/gate_policy.yaml

demo-regression:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m llm_eval.cli run --dataset datasets/rag_qa_golden.yaml --target simulated:baseline-v1 --suite rag --run-id rag-base-fail
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m llm_eval.cli run --dataset datasets/rag_qa_golden.yaml --target simulated:regressed-v3 --suite rag --run-id rag-regressed
	-PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m llm_eval.cli gate --baseline rag-base-fail --candidate rag-regressed --policy configs/gate_policy.yaml --report-out reports/rag_regressed.md

serve:
	PYTHONPATH=$(PYTHONPATH) $(PYTHON) -m uvicorn llm_eval.api.app:app --host 0.0.0.0 --port 8080 --reload

clean:
	rm -rf .llmeval reports build dist *.egg-info
	find . -type d -name "__pycache__" -exec rm -rf {} +
