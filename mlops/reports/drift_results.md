# Drift results: KITTI (reference) vs BDD100K (current)

| Table | Column | Method | Score | Column threshold | Drifted | Control score |
|---|---|---|---|---|---|---|
| boxes | confidence | wasserstein | 0.3547 | 0.1 | yes | 0.0442 |
| boxes | box_width | wasserstein | 0.4164 | 0.1 | yes | 0.0517 |
| boxes | box_height | wasserstein | 0.288 | 0.1 | yes | 0.0328 |
| boxes | box_area | wasserstein | 0.068 | 0.1 | no | 0.033 |
| boxes | class_name | jensenshannon | 0.0868 | 0.1 | no | 0.0301 |
| images | detections | wasserstein | 0.1958 | 0.1 | yes | 0.1119 |
| images | mean_confidence | wasserstein | 1.5501 | 0.1 | yes | 0.1504 |

Drifted share: 0.7143 (threshold 0.5). Drift detected: yes.
Control (KITTI vs KITTI) drifted share: 0.2857. Drift detected: no.

| Statistic | KITTI | BDD100K |
|---|---|---|
| images | 500 | 1000 |
| detections | 2645 | 4588 |
| detections_per_image | 5.29 | 4.59 |
| median_confidence | 0.839 | 0.752 |
| median_box_area | 0.00667 | 0.00753 |
| share_car | 0.818 | 0.892 |
| share_pedestrian | 0.109 | 0.079 |
| share_cyclist | 0.044 | 0.013 |
| share_truck | 0.029 | 0.016 |
