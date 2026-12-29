<!-- generated from rq3.csv; do not edit -->

| scope | model | source | dataset | mode | k_shot | temperature_source | variant | n_runs | temperature | ece_raw | ece_tscaled | nll_raw | nll_tscaled | brier_raw | aurc | acc_100 | acc_90 | acc_80 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| in_domain | dino_probe |  | dermacon | grouped |  | validation | h0 | 25 | 0.7825 | 0.0927 | 0.0553 | 1.3822 | 1.3566 | 0.6518 | 0.3722 | 0.5055 | 0.5313 | 0.5567 |
| in_domain | dino_probe |  | dermacon | leaky |  | validation | h0 | 25 | 0.832 | 0.0831 | 0.0527 | 1.3111 | 1.286 | 0.626 | 0.3437 | 0.525 | 0.5534 | 0.5777 |
| in_domain | dino_probe |  | skindiseasebd | leaky |  | validation | h0 | 25 | 0.4965 | 0.0711 | 0.0134 | 0.1429 | 0.0948 | 0.0579 | 0.004 | 0.9723 | 0.9911 | 0.9941 |
| in_domain | dino_probe |  | skindisnet | grouped |  | validation | h0 | 25 | 0.9133 | 0.1109 | 0.0988 | 1.4107 | 1.3591 | 0.6822 | 0.3812 | 0.4512 | 0.4742 | 0.4988 |
| in_domain | dino_probe |  | skindisnet | leaky |  | validation | h0 | 25 | 0.7704 | 0.0693 | 0.0195 | 0.5741 | 0.5538 | 0.2929 | 0.0659 | 0.8018 | 0.8411 | 0.8764 |
