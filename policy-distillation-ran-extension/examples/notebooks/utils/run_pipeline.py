import logging

def run_pipeline_silently(pipeline, dataset, logfile, fh, noisy_names=None, path="../results_new/", stakeholder_dir=None):
    """
    Run pipeline.run(dataset, path=...) while silencing notebook output and saving logs to logfile.
    Args:
        pipeline: Pipeline object
        dataset: PromptDataset or compatible dataset
        logfile: Path to log file (str or Path)
        fh: FileHandler already attached to your logger
        stakeholder: Stakeholder name (required parameter) # chnage this
        noisy_names: List of logger names to silence (optional)
        path: Path to save results (default: "../results/")
    Returns:
        expl: Output from pipeline.run
    """
    import os, logging
    from pathlib import Path
    from contextlib import redirect_stdout, redirect_stderr

    if noisy_names is None:
        noisy_names = [
            "", "LiteLLM", "LiteLLM Proxy", "LiteLLM Router",
            "litellm", "litellm.llms", "litellm.llms.huggingface",
            "litellm.llms.huggingface.chat", "litellm.llms.huggingface.chat.transformation",
            "transformers", "sentence_transformers",
            "httpx", "urllib3", "logger"
        ]

    snapshots = {}
    added_file_to = set()
    for name in noisy_names:
        lg = logging.getLogger(name)
        snapshots[lg] = list(lg.handlers)
        lg.handlers = [h for h in lg.handlers if not isinstance(h, logging.StreamHandler)]
        if fh not in lg.handlers:
            lg.addHandler(fh)
            added_file_to.add(lg)
        lg.propagate = False

    with open(logfile, "a") as f, redirect_stdout(f), redirect_stderr(f):
        saved_out, saved_err = os.dup(1), os.dup(2)
        try:
            os.dup2(f.fileno(), 1)
            os.dup2(f.fileno(), 2)

            # RUNNING THE PIPELINE
            expl = pipeline.run(dataset, results_path=path, stakeholder_dir=stakeholder_dir)
        finally:
            # this is needed to restore print functionality in notebook
            os.dup2(saved_out, 1); os.close(saved_out)
            os.dup2(saved_err, 2); os.close(saved_err)

    for lg, hs in snapshots.items():
        lg.handlers = hs

    # print(f" Logs for this run saved to {logfile}")
    return expl
