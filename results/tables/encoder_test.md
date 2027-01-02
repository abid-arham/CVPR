<!-- generated from encoder_test.csv; do not edit -->

| source | target | patients | encoder | arm | n | balanced_accuracy | ci_low | ci_high | recall_contact_dermatitis | recall_eczema | recall_scabies | recall_tinea_corporis | ece_raw | ece | acc@100 | acc@80 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dermacon | skindisnet | all | dinov2 | source | 383 | 0.4106 | 0.3605 | 0.4584 | 0.3273 | 0.3565 | 0.3556 | 0.6029 |  |  |  |  |
| dermacon | skindisnet | all | dinov2 | local_all | 383 | 0.5981 | 0.5569 | 0.6386 | 0.5191 | 0.467 | 0.7844 | 0.6221 |  |  |  |  |
| dermacon | skindisnet | all | dinov2 | equal5 | 383 | 0.4523 | 0.4102 | 0.4957 | 0.3027 | 0.3548 | 0.6033 | 0.5485 |  |  |  |  |
| dermacon | skindisnet | all | dinov2 | half5 | 383 | 0.482 | 0.4454 | 0.5193 | 0.2809 | 0.3565 | 0.7244 | 0.5662 |  |  |  |  |
| dermacon | skindisnet | all | dinov2 | equal10 | 383 | 0.4708 | 0.4301 | 0.5134 | 0.3145 | 0.3591 | 0.6567 | 0.5529 | 0.2137 | 0.0462 | 0.4648 | 0.4984 |
| dermacon | skindisnet | all | dinov2 | half10 | 383 | 0.5036 | 0.4678 | 0.5402 | 0.2936 | 0.3817 | 0.7333 | 0.6059 | 0.1982 | 0.0445 | 0.4883 | 0.5408 |
| dermacon | skindisnet | all | dinov2 | equal20 | 383 | 0.4826 | 0.4422 | 0.5239 | 0.3127 | 0.3687 | 0.7078 | 0.5412 |  |  |  |  |
| dermacon | skindisnet | all | dinov2 | half20 | 383 | 0.509 | 0.4729 | 0.5456 | 0.2927 | 0.3904 | 0.7589 | 0.5941 |  |  |  |  |
| dermacon | skindisnet | all | dermlip | source | 383 | 0.5265 | 0.4832 | 0.5698 | 0.1636 | 0.4783 | 0.6111 | 0.8529 |  |  |  |  |
| dermacon | skindisnet | all | dermlip | local_all | 383 | 0.6192 | 0.5791 | 0.6586 | 0.4582 | 0.4513 | 0.8378 | 0.7294 |  |  |  |  |
| dermacon | skindisnet | all | dermlip | equal5 | 383 | 0.5457 | 0.5042 | 0.5885 | 0.2627 | 0.4878 | 0.66 | 0.7721 |  |  |  |  |
| dermacon | skindisnet | all | dermlip | half5 | 383 | 0.5587 | 0.5253 | 0.5931 | 0.2873 | 0.4643 | 0.7567 | 0.7265 |  |  |  |  |
| dermacon | skindisnet | all | dermlip | equal10 | 383 | 0.5552 | 0.5138 | 0.598 | 0.3155 | 0.4913 | 0.6889 | 0.725 | 0.0603 | 0.0657 | 0.5287 | 0.567 |
| dermacon | skindisnet | all | dermlip | half10 | 383 | 0.5635 | 0.5304 | 0.5972 | 0.3064 | 0.4809 | 0.7578 | 0.7088 | 0.0861 | 0.0583 | 0.5339 | 0.5899 |
| dermacon | skindisnet | all | dermlip | equal20 | 383 | 0.5626 | 0.5191 | 0.6069 | 0.3436 | 0.4904 | 0.7267 | 0.6897 |  |  |  |  |
| dermacon | skindisnet | all | dermlip | half20 | 383 | 0.578 | 0.5449 | 0.6113 | 0.2982 | 0.4965 | 0.7878 | 0.7294 |  |  |  |  |
| dermacon | skindisnet | all | dermfm | source | 383 | 0.5404 | 0.4969 | 0.5822 | 0.0909 | 0.6435 | 0.5889 | 0.8382 |  |  |  |  |
| dermacon | skindisnet | all | dermfm | local_all | 383 | 0.6199 | 0.5782 | 0.6611 | 0.52 | 0.4487 | 0.8022 | 0.7088 |  |  |  |  |
| dermacon | skindisnet | all | dermfm | equal5 | 383 | 0.5725 | 0.5308 | 0.6139 | 0.2082 | 0.6252 | 0.6567 | 0.8 |  |  |  |  |
| dermacon | skindisnet | all | dermfm | half5 | 383 | 0.5768 | 0.5411 | 0.6117 | 0.2691 | 0.567 | 0.7256 | 0.7456 |  |  |  |  |
| dermacon | skindisnet | all | dermfm | equal10 | 383 | 0.5806 | 0.5384 | 0.6229 | 0.2691 | 0.5939 | 0.68 | 0.7794 | 0.0993 | 0.0709 | 0.5614 | 0.6176 |
| dermacon | skindisnet | all | dermfm | half10 | 383 | 0.5814 | 0.5453 | 0.6169 | 0.3036 | 0.547 | 0.7322 | 0.7426 | 0.1155 | 0.054 | 0.5535 | 0.6013 |
| dermacon | skindisnet | all | dermfm | equal20 | 383 | 0.5881 | 0.5463 | 0.6293 | 0.2982 | 0.5765 | 0.71 | 0.7676 |  |  |  |  |
| dermacon | skindisnet | all | dermfm | half20 | 383 | 0.5855 | 0.5493 | 0.6206 | 0.3064 | 0.5261 | 0.7478 | 0.7618 |  |  |  |  |
| dermacon | skindisnet | unseen_in_pilot | dinov2 | source | 107 | 0.345 | 0.2621 | 0.4297 | 0.08 | 0.2759 | 0.4643 | 0.56 |  |  |  |  |
| dermacon | skindisnet | unseen_in_pilot | dinov2 | local_all | 107 | 0.629 | 0.5521 | 0.7045 | 0.54 | 0.5345 | 0.8536 | 0.588 |  |  |  |  |
| dermacon | skindisnet | unseen_in_pilot | dinov2 | equal5 | 107 | 0.4093 | 0.3374 | 0.4809 | 0.14 | 0.3414 | 0.6679 | 0.488 |  |  |  |  |
| dermacon | skindisnet | unseen_in_pilot | dinov2 | half5 | 107 | 0.4552 | 0.3912 | 0.518 | 0.16 | 0.331 | 0.7857 | 0.544 |  |  |  |  |
| dermacon | skindisnet | unseen_in_pilot | dinov2 | equal10 | 107 | 0.4456 | 0.3773 | 0.5129 | 0.172 | 0.3552 | 0.7393 | 0.516 |  |  |  |  |
| dermacon | skindisnet | unseen_in_pilot | dinov2 | half10 | 107 | 0.4976 | 0.4345 | 0.5594 | 0.2 | 0.3966 | 0.8179 | 0.576 |  |  |  |  |
| dermacon | skindisnet | unseen_in_pilot | dinov2 | equal20 | 107 | 0.4804 | 0.4098 | 0.5495 | 0.236 | 0.4 | 0.7857 | 0.5 |  |  |  |  |
| dermacon | skindisnet | unseen_in_pilot | dinov2 | half20 | 107 | 0.5144 | 0.4484 | 0.5771 | 0.24 | 0.4414 | 0.8321 | 0.544 |  |  |  |  |
| dermacon | skindisnet | unseen_in_pilot | dermlip | source | 107 | 0.4731 | 0.3906 | 0.5545 | 0.08 | 0.4138 | 0.6786 | 0.72 |  |  |  |  |
| dermacon | skindisnet | unseen_in_pilot | dermlip | local_all | 107 | 0.6452 | 0.5706 | 0.719 | 0.496 | 0.5034 | 0.9214 | 0.66 |  |  |  |  |
| dermacon | skindisnet | unseen_in_pilot | dermlip | equal5 | 107 | 0.4797 | 0.4021 | 0.5586 | 0.16 | 0.3966 | 0.6821 | 0.68 |  |  |  |  |
| dermacon | skindisnet | unseen_in_pilot | dermlip | half5 | 107 | 0.5172 | 0.4524 | 0.5843 | 0.264 | 0.4069 | 0.7857 | 0.612 |  |  |  |  |
| dermacon | skindisnet | unseen_in_pilot | dermlip | equal10 | 107 | 0.505 | 0.427 | 0.5838 | 0.244 | 0.4069 | 0.725 | 0.644 |  |  |  |  |
| dermacon | skindisnet | unseen_in_pilot | dermlip | half10 | 107 | 0.5464 | 0.487 | 0.6074 | 0.276 | 0.4483 | 0.8214 | 0.64 |  |  |  |  |
| dermacon | skindisnet | unseen_in_pilot | dermlip | equal20 | 107 | 0.5329 | 0.4532 | 0.6127 | 0.296 | 0.4069 | 0.7929 | 0.636 |  |  |  |  |
| dermacon | skindisnet | unseen_in_pilot | dermlip | half20 | 107 | 0.5783 | 0.519 | 0.6373 | 0.308 | 0.4724 | 0.8607 | 0.672 |  |  |  |  |
| dermacon | skindisnet | unseen_in_pilot | dermfm | source | 107 | 0.5359 | 0.4617 | 0.6096 | 0.04 | 0.6207 | 0.6429 | 0.84 |  |  |  |  |
| dermacon | skindisnet | unseen_in_pilot | dermfm | local_all | 107 | 0.6038 | 0.5266 | 0.6797 | 0.444 | 0.4172 | 0.8821 | 0.672 |  |  |  |  |
| dermacon | skindisnet | unseen_in_pilot | dermfm | equal5 | 107 | 0.5707 | 0.4987 | 0.6432 | 0.12 | 0.6241 | 0.7429 | 0.796 |  |  |  |  |
| dermacon | skindisnet | unseen_in_pilot | dermfm | half5 | 107 | 0.5679 | 0.5068 | 0.6281 | 0.184 | 0.5345 | 0.825 | 0.728 |  |  |  |  |
| dermacon | skindisnet | unseen_in_pilot | dermfm | equal10 | 107 | 0.5764 | 0.5029 | 0.6515 | 0.176 | 0.5828 | 0.775 | 0.772 |  |  |  |  |
| dermacon | skindisnet | unseen_in_pilot | dermfm | half10 | 107 | 0.5786 | 0.5157 | 0.6424 | 0.22 | 0.5138 | 0.8286 | 0.752 |  |  |  |  |
| dermacon | skindisnet | unseen_in_pilot | dermfm | equal20 | 107 | 0.5896 | 0.5179 | 0.6616 | 0.196 | 0.569 | 0.8214 | 0.772 |  |  |  |  |
| dermacon | skindisnet | unseen_in_pilot | dermfm | half20 | 107 | 0.5867 | 0.5233 | 0.6495 | 0.244 | 0.5034 | 0.8393 | 0.76 |  |  |  |  |
| skindisnet | dermacon | all | dinov2 | source | 703 | 0.3742 | 0.3438 | 0.4047 | 0.2661 | 0.7515 | 0.0529 | 0.4262 |  |  |  |  |
| skindisnet | dermacon | all | dinov2 | local_all | 703 | 0.676 | 0.6471 | 0.704 | 0.3435 | 0.703 | 0.85 | 0.8074 |  |  |  |  |
| skindisnet | dermacon | all | dinov2 | equal5 | 703 | 0.4428 | 0.4126 | 0.4733 | 0.2855 | 0.6848 | 0.2424 | 0.5586 |  |  |  |  |
| skindisnet | dermacon | all | dinov2 | half5 | 703 | 0.5 | 0.477 | 0.523 | 0.3202 | 0.6412 | 0.4471 | 0.5914 |  |  |  |  |
| skindisnet | dermacon | all | dinov2 | equal10 | 703 | 0.4828 | 0.453 | 0.513 | 0.2766 | 0.6588 | 0.3806 | 0.6152 | 0.1272 | 0.0585 | 0.4979 | 0.5445 |
| skindisnet | dermacon | all | dinov2 | half10 | 703 | 0.5547 | 0.5317 | 0.5777 | 0.329 | 0.6497 | 0.6 | 0.6402 | 0.0873 | 0.0689 | 0.5768 | 0.6174 |
| skindisnet | dermacon | all | dinov2 | equal20 | 703 | 0.5401 | 0.5104 | 0.5696 | 0.2911 | 0.6352 | 0.5588 | 0.6754 |  |  |  |  |
| skindisnet | dermacon | all | dinov2 | half20 | 703 | 0.5907 | 0.5664 | 0.6144 | 0.3516 | 0.6315 | 0.6988 | 0.6807 |  |  |  |  |
| skindisnet | dermacon | all | dermlip | source | 703 | 0.4733 | 0.4369 | 0.5093 | 0.5806 | 0.3333 | 0.3235 | 0.6557 |  |  |  |  |
| skindisnet | dermacon | all | dermlip | local_all | 703 | 0.7014 | 0.6704 | 0.7319 | 0.429 | 0.6939 | 0.8559 | 0.8266 |  |  |  |  |
| skindisnet | dermacon | all | dermlip | equal5 | 703 | 0.5045 | 0.4693 | 0.5392 | 0.525 | 0.3897 | 0.4224 | 0.6811 |  |  |  |  |
| skindisnet | dermacon | all | dermlip | half5 | 703 | 0.6019 | 0.5797 | 0.6244 | 0.3766 | 0.5648 | 0.7659 | 0.7004 |  |  |  |  |
| skindisnet | dermacon | all | dermlip | equal10 | 703 | 0.534 | 0.4991 | 0.5689 | 0.4992 | 0.4236 | 0.5088 | 0.7045 | 0.0742 | 0.0661 | 0.5519 | 0.6157 |
| skindisnet | dermacon | all | dermlip | half10 | 703 | 0.6409 | 0.6167 | 0.664 | 0.3944 | 0.6176 | 0.8259 | 0.7258 | 0.0905 | 0.0683 | 0.6629 | 0.7162 |
| skindisnet | dermacon | all | dermlip | equal20 | 703 | 0.5733 | 0.5393 | 0.6073 | 0.4661 | 0.4691 | 0.6276 | 0.7303 |  |  |  |  |
| skindisnet | dermacon | all | dermlip | half20 | 703 | 0.6694 | 0.6442 | 0.6947 | 0.4226 | 0.6497 | 0.8506 | 0.7549 |  |  |  |  |
| skindisnet | dermacon | all | dermfm | source | 703 | 0.5688 | 0.5332 | 0.6043 | 0.4677 | 0.4606 | 0.5765 | 0.7705 |  |  |  |  |
| skindisnet | dermacon | all | dermfm | local_all | 703 | 0.7298 | 0.6997 | 0.7598 | 0.5306 | 0.7176 | 0.8724 | 0.7988 |  |  |  |  |
| skindisnet | dermacon | all | dermfm | equal5 | 703 | 0.5832 | 0.5491 | 0.6178 | 0.4629 | 0.463 | 0.6312 | 0.7758 |  |  |  |  |
| skindisnet | dermacon | all | dermfm | half5 | 703 | 0.6424 | 0.6196 | 0.6655 | 0.4218 | 0.5588 | 0.8388 | 0.7504 |  |  |  |  |
| skindisnet | dermacon | all | dermfm | equal10 | 703 | 0.6008 | 0.5675 | 0.6345 | 0.4524 | 0.4691 | 0.6994 | 0.7824 | 0.0894 | 0.0576 | 0.6351 | 0.6886 |
| skindisnet | dermacon | all | dermfm | half10 | 703 | 0.6691 | 0.6459 | 0.6919 | 0.454 | 0.6042 | 0.8659 | 0.752 | 0.082 | 0.0526 | 0.6942 | 0.7518 |
| skindisnet | dermacon | all | dermfm | equal20 | 703 | 0.6193 | 0.5871 | 0.6515 | 0.4387 | 0.4745 | 0.7741 | 0.7898 |  |  |  |  |
| skindisnet | dermacon | all | dermfm | half20 | 703 | 0.6867 | 0.6622 | 0.7108 | 0.4702 | 0.6267 | 0.8876 | 0.7623 |  |  |  |  |
| skindisnet | dermacon | unseen_in_pilot | dinov2 | source | 229 | 0.408 | 0.3549 | 0.4612 | 0.3043 | 0.7843 | 0.0612 | 0.4819 |  |  |  |  |
| skindisnet | dermacon | unseen_in_pilot | dinov2 | local_all | 229 | 0.6624 | 0.612 | 0.7121 | 0.313 | 0.698 | 0.8469 | 0.7916 |  |  |  |  |
| skindisnet | dermacon | unseen_in_pilot | dinov2 | equal5 | 229 | 0.4573 | 0.4064 | 0.5073 | 0.2652 | 0.7353 | 0.2082 | 0.6205 |  |  |  |  |
| skindisnet | dermacon | unseen_in_pilot | dinov2 | half5 | 229 | 0.5044 | 0.4649 | 0.5442 | 0.2891 | 0.6941 | 0.4102 | 0.6241 |  |  |  |  |
| skindisnet | dermacon | unseen_in_pilot | dinov2 | equal10 | 229 | 0.4897 | 0.4396 | 0.5397 | 0.2435 | 0.7059 | 0.3469 | 0.6627 |  |  |  |  |
| skindisnet | dermacon | unseen_in_pilot | dinov2 | half10 | 229 | 0.5579 | 0.5159 | 0.6002 | 0.3 | 0.6922 | 0.5673 | 0.6723 |  |  |  |  |
| skindisnet | dermacon | unseen_in_pilot | dinov2 | equal20 | 229 | 0.5406 | 0.4892 | 0.5914 | 0.2522 | 0.6902 | 0.5163 | 0.7036 |  |  |  |  |
| skindisnet | dermacon | unseen_in_pilot | dinov2 | half20 | 229 | 0.5834 | 0.5405 | 0.6268 | 0.313 | 0.6686 | 0.6531 | 0.6988 |  |  |  |  |
| skindisnet | dermacon | unseen_in_pilot | dermlip | source | 229 | 0.4798 | 0.4151 | 0.5429 | 0.6087 | 0.3333 | 0.3265 | 0.6506 |  |  |  |  |
| skindisnet | dermacon | unseen_in_pilot | dermlip | local_all | 229 | 0.6896 | 0.6365 | 0.7425 | 0.4043 | 0.7196 | 0.8367 | 0.7976 |  |  |  |  |
| skindisnet | dermacon | unseen_in_pilot | dermlip | equal5 | 229 | 0.4981 | 0.4366 | 0.5595 | 0.5239 | 0.4098 | 0.3816 | 0.6771 |  |  |  |  |
| skindisnet | dermacon | unseen_in_pilot | dermlip | half5 | 229 | 0.6092 | 0.5701 | 0.6479 | 0.3522 | 0.6039 | 0.7878 | 0.6928 |  |  |  |  |
| skindisnet | dermacon | unseen_in_pilot | dermlip | equal10 | 229 | 0.5292 | 0.4676 | 0.5912 | 0.5 | 0.4431 | 0.4714 | 0.7024 |  |  |  |  |
| skindisnet | dermacon | unseen_in_pilot | dermlip | half10 | 229 | 0.6387 | 0.5975 | 0.6791 | 0.3652 | 0.6392 | 0.8286 | 0.7217 |  |  |  |  |
| skindisnet | dermacon | unseen_in_pilot | dermlip | equal20 | 229 | 0.5834 | 0.5236 | 0.6429 | 0.4739 | 0.4902 | 0.6347 | 0.7349 |  |  |  |  |
| skindisnet | dermacon | unseen_in_pilot | dermlip | half20 | 229 | 0.6648 | 0.6207 | 0.7086 | 0.3891 | 0.6627 | 0.8469 | 0.7602 |  |  |  |  |
| skindisnet | dermacon | unseen_in_pilot | dermfm | source | 229 | 0.5592 | 0.4951 | 0.6242 | 0.4348 | 0.451 | 0.5918 | 0.759 |  |  |  |  |
| skindisnet | dermacon | unseen_in_pilot | dermfm | local_all | 229 | 0.7686 | 0.72 | 0.8163 | 0.5826 | 0.802 | 0.8959 | 0.794 |  |  |  |  |
| skindisnet | dermacon | unseen_in_pilot | dermfm | equal5 | 229 | 0.5689 | 0.5069 | 0.6316 | 0.4478 | 0.451 | 0.6082 | 0.7687 |  |  |  |  |
| skindisnet | dermacon | unseen_in_pilot | dermfm | half5 | 229 | 0.6477 | 0.6088 | 0.6864 | 0.4043 | 0.5882 | 0.849 | 0.7494 |  |  |  |  |
| skindisnet | dermacon | unseen_in_pilot | dermfm | equal10 | 229 | 0.5868 | 0.5257 | 0.6472 | 0.4435 | 0.4549 | 0.6694 | 0.7795 |  |  |  |  |
| skindisnet | dermacon | unseen_in_pilot | dermfm | half10 | 229 | 0.6719 | 0.6307 | 0.712 | 0.4435 | 0.6275 | 0.8735 | 0.7434 |  |  |  |  |
| skindisnet | dermacon | unseen_in_pilot | dermfm | equal20 | 229 | 0.6079 | 0.5487 | 0.6658 | 0.4391 | 0.4608 | 0.7449 | 0.7867 |  |  |  |  |
| skindisnet | dermacon | unseen_in_pilot | dermfm | half20 | 229 | 0.6918 | 0.6495 | 0.7329 | 0.4587 | 0.6529 | 0.9061 | 0.7494 |  |  |  |  |
