$ErrorActionPreference = "Stop"
function Run { pdm $args; if ($LASTEXITCODE -ne 0) { throw "Gagal: pdm $args" } }
Run install
Run run python scripts/audit_dataset.py
Run run python scripts/prepare_dataset.py
Run run python scripts/train_mobilenetv2.py
Run run python scripts/train_resnet50.py
Run run python scripts/evaluate_models.py
Run run streamlit run app.py
