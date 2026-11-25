import yaml

from mp164.config import load_params, resolve


def load_findings(params=None):
    params = params or load_params()
    with open(resolve(params["paths"]["findings"])) as f:
        return yaml.safe_load(f)


def update_findings(section, values, params=None):
    params = params or load_params()
    findings = load_findings(params)
    findings[section].update(values)
    with open(resolve(params["paths"]["findings"]), "w") as f:
        yaml.safe_dump(findings, f, sort_keys=False, allow_unicode=True)
    return findings
