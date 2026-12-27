# Protocol v1 (frozen 2026-12-16T18:54:48+00:00)

## Hypotheses (one family, Holm at 0.05)

* **H1 Robustness:** mean weighted-F1 over the S1 (missing-modality) conditions; UA-CMT minus B4; holds if Holm-adjusted p < 0.05. MDE on test about 1.314.
* **H2 Calibration:** mean ECE (15 bins) over the held-out S2 conditions; B5_ts minus UA-CMT (positive = UA-CMT better calibrated); holds if Holm-adjusted p < 0.05. MDE on test about 0.041.
* **H3 Reliability scores' validity:** rate at which the lowest gate is the corrupted modality (held-out S2, utterances with all three modalities, ties share the credit); hit rate minus 1/3; holds if Holm-adjusted p < 0.05. MDE on test about 0.004.
* **H4 Conflict:** mean AURC over the S3 (swap) conditions, ranked by the top probability; B6_ds minus UA-CMT (positive = UA-CMT better); holds if Holm-adjusted p < 0.05. MDE on test about 0.014.

## G0

* G0 holds if the upper limit of the one-sided 95% interval of B5_ens minus UA-CMT (clean test weighted-F1) is below 1.0 (rule: best baseline).

## Bootstrap

* 10000 replicates (secondary and exploratory: 2000), seed 0; test dialogues with replacement, shared by all systems and conditions; each system's five seeds resampled independently; basic 95% intervals; one-sided p from the shifted replicates.

## Secondary and exploratory

* Secondary: UA-CMT_A5 (H1, H2, H4 and G0 with each secondary system in UA-CMT's place, plus its H3 hit rate; no correction).
* Exploratory: every system on clean test and all 49 conditions; ablations A1 to A6 minus UA-CMT; the natural-conflict subset; whether B5_ens calibrates better than UA-CMT under held-out corruption.
* Natural conflict: an utterance with at least two modalities, two of whose B1 models (probabilities averaged over the five seeds, clean input) predict different classes, each with probability at least 0.70; fixed before any fused model is scored on test (dev: 4 of 1109 utterances).

## Pre-specified interpretation

* If H1 holds but H2 does not, gating improves robustness but its confidence needs post-hoc calibration.
* If the ensemble (B5_ens) calibrates better than UA-CMT under held-out corruption, single-pass evidential fusion does not replace model averaging in this setting.
* If H3 fails, the gates do not track input quality and should not be presented to users as explanations.
* If H4 fails, the conflict discount adds nothing over Dempster-Shafer late fusion.
* Every outcome is reported, whatever its direction.

## Deviations from the proposal

* Each modality's summary h_m is the mean of its stream's tokens over time (the proposal says attention-pooled), so UA-CMT and B6 share the same unimodal heads.
* The fusion width is d = 128 with the starting settings of notebooks 05 to 09, not the planned d = 256, dropout 0.1 and learning rate 1e-4. Learning rate, dropout, lambda_u and the augmentation probabilities were then tuned as planned: 30 random-search trials per system, one training seed (1000) per trial, chosen by clean validation weighted-F1.
* S2 additive noise is Gaussian at 0.5, 1 and 2 training standard deviations, not at signal-to-noise ratios of 10, 5 and 0 dB.
* The held-out S2 family is temporal shuffling (as planned) plus channel dropout of 25, 50 and 75% of the feature dimensions, added because shuffling barely changes models that average over time. Raw-signal corruptions (extension) are not run.
* S3 synthetic swaps are built with all three modalities present; the two-modality variant was not built.
* Intervals are basic (reflected) bootstrap intervals, not percentile intervals: resampling inflates ECE, so percentile intervals for ECE lie above the estimate (simulation in notebook 07). One-sided p-values are as planned.
* Secondary and exploratory analyses use 2000 bootstrap replicates; the confirmatory ones use 10000.
* A5 replaces only the fused evidential head by a softmax head trained with cross-entropy. The unimodal evidential heads, the gates and the conflict stay, and the discount multiplies the logits by (1 - c*)^gamma. The epoch is chosen with dropout off, and the predictions use 20 Monte Carlo dropout passes. A6 removes swaps and corruption and keeps modality dropout.
* The second corpus (IEMOCAP or CMU-MOSEI) is not part of this protocol.

## Frozen files (SHA-256)

* `features/meld/manifest.csv` 0e21edb5701aa081017d6b821fc2acf1cb2d018091b5d748e0a924022a14af7f
* `features/meld/test_audio.npz` 46f6f2a27a4cc6af88f618630d75648c1d4d702f509b98bc69cf6acf4b9afa55
* `features/meld/test_text.npz` a0b641e7784e6bdc558e7c5e722887b9ed723fbadf0d71b529c8351b7bab36ae
* `features/meld/test_video.npz` 0c6e125d4f2e9f71b9794f9a828ce4e7b4a2739447c731ef8f3f02d9e5e1a501
* `results/ablations/checkpoints/UA-CMT_A1__seed0.pt` 1324155dfb6b3978ba5a54f0b774e5bacd39b010b0b4bd4a16d99d44850e5486
* `results/ablations/checkpoints/UA-CMT_A1__seed1.pt` a5c7ff059f2f28941c380528056286d295980112c576a6cfaca8f3108d38ad7d
* `results/ablations/checkpoints/UA-CMT_A1__seed2.pt` 81aeda6b6b1a49470aa87e9bec90318f230aad389ce64050965cbddc1835b766
* `results/ablations/checkpoints/UA-CMT_A1__seed3.pt` 94e655687c180ebb0c46a67cb98cf4f6ef96f5c45a5233e602e140fdae02cfae
* `results/ablations/checkpoints/UA-CMT_A1__seed4.pt` 1863a3049a5c25829a4e1ffc6e6bbba7d475cd720064127aef97b55ed685ed71
* `results/ablations/checkpoints/UA-CMT_A2__seed0.pt` afce478d58e1a86f4b1b14804364f08e18f672f07d12d91b2fd799b442069c8d
* `results/ablations/checkpoints/UA-CMT_A2__seed1.pt` e260caaa08cde5756af69c07d9ef8411ec70f7d971b6b9d6f64cb61ed9d51baf
* `results/ablations/checkpoints/UA-CMT_A2__seed2.pt` badadd345d23eb4aeb3e2b57300ff501d4736fcecf7cb35c484b4a260e07fc6e
* `results/ablations/checkpoints/UA-CMT_A2__seed3.pt` 8e12c12fcd9015c42324ce66cd1e327431d51d485c43df229db28e202d9fcc64
* `results/ablations/checkpoints/UA-CMT_A2__seed4.pt` 637e5b4456abf21819cb5edfc60a6b1e4ade67587851bd6503341bedccc15897
* `results/ablations/checkpoints/UA-CMT_A3__seed0.pt` 7f8f6ce0c56638cfa226116c1f5f8af0d12207eb1775291cb8886353431545e4
* `results/ablations/checkpoints/UA-CMT_A3__seed1.pt` 79d8df71329ae9983312893019bf82dac8058b65a8ebe54a0cc4f6d763f3fafc
* `results/ablations/checkpoints/UA-CMT_A3__seed2.pt` 2ffab647fb7944d615d0e6c432e82954fda423fe1393661790e8fee4d1b4a224
* `results/ablations/checkpoints/UA-CMT_A3__seed3.pt` 7bdb8f8732bcafb37bf7399757a758dcacc468a7917df5614731492c237d9e9d
* `results/ablations/checkpoints/UA-CMT_A3__seed4.pt` 6b86c8313a23c9524dade78c2602adbb4411d459a7514e88348ef88f6f8fc352
* `results/ablations/checkpoints/UA-CMT_A4__seed0.pt` 844009feceb36739d1666875e93c05f93742ebecc9ad5bf7a4de02fcbc5304c2
* `results/ablations/checkpoints/UA-CMT_A4__seed1.pt` e1e78cf9c4eae338b090d8fef6b8b0fd20d29d88fef834bc1554fd557439c6fc
* `results/ablations/checkpoints/UA-CMT_A4__seed2.pt` 75c352a7fa8263aec6a3685cc6ea006f54d3f84bd19ee165f3ce36e6253ee8c1
* `results/ablations/checkpoints/UA-CMT_A4__seed3.pt` e161a3b4c11ae24d547a7b56ffbc357e7d186dc4106e3ffde3231ea6087ef117
* `results/ablations/checkpoints/UA-CMT_A4__seed4.pt` 9675008ad907070f7ee859e37d4abe78c1add026bba01106841511f75f7d8257
* `results/ablations/checkpoints/UA-CMT_A5__seed0.pt` 82a089aab61f100cb82a7bd57b1cea477cf08836f5ab71ed617adc0fe4572b42
* `results/ablations/checkpoints/UA-CMT_A5__seed1.pt` b7dfc59cff690dafe95097254c8655adab7afc9dd989b41fa95dd289776da0f1
* `results/ablations/checkpoints/UA-CMT_A5__seed2.pt` 3ca7010ea0eec5820b5ca4c7fe7067d01aa280e25bbd88a292884ffbe7b0d71d
* `results/ablations/checkpoints/UA-CMT_A5__seed3.pt` 01d4cb4572786e7188a199dabb3814e2fbe5df1b318888b5d82e10274759bcdf
* `results/ablations/checkpoints/UA-CMT_A5__seed4.pt` d519bdd20a74349cd3f796f77daff73d49173f30ecde3178a27d82f8be74a3c0
* `results/ablations/checkpoints/UA-CMT_A6__seed0.pt` 7c43e46e1586363345f67aeec9c1252ce180f857aec3048baf3614144a8d9aed
* `results/ablations/checkpoints/UA-CMT_A6__seed1.pt` a33ddc6e68e0c531045fa83646b341f4c245f8835288a672ae5c19236dc34319
* `results/ablations/checkpoints/UA-CMT_A6__seed2.pt` b505e70684b9ea32a41e17851e400e15ed3790f82085ea024c3aa79ea16675c3
* `results/ablations/checkpoints/UA-CMT_A6__seed3.pt` 57b3089f6e17579da0cefce7d9e9a8c92b7182339c20753adf7a6872183dccb9
* `results/ablations/checkpoints/UA-CMT_A6__seed4.pt` 0f4d61bf6ae2052a88fbff36c2e4275c3d01662820fca1a216e79bbbd7ffc700
* `results/aug/tuning/selected_settings.json` 53daa08fdc48b6a34e45e5bf32902b62d03fdd44bc209b6a9946ed43003455f5
* `results/final/checkpoints/B1_audio__seed0.pt` 4cd1c38fdadb7ce8d8c1806221b8bb70e81e4a9c06dcb9818dc7b557621d76a0
* `results/final/checkpoints/B1_audio__seed1.pt` b44c786438ddf73536403d149e62e63558949f388a4947126c430284a8bdeed5
* `results/final/checkpoints/B1_audio__seed2.pt` d7734e93532a15239f9dd2ed747d80ee37246ee38609ebb5689ea3fdf2325c84
* `results/final/checkpoints/B1_audio__seed3.pt` f4d94bbf944c8b8652fece46f5cf871b1584cea3a83c3d0d4aaec8807c288a73
* `results/final/checkpoints/B1_audio__seed4.pt` 2fba553105d0202ce66ed75f082724ab40001f5d79ec252ea3524ae8a98ef6f7
* `results/final/checkpoints/B1_text__seed0.pt` e612144654b7f8869bf3ecf12a75228bdaac6a6ce733889f15d83a6f00c8d3e0
* `results/final/checkpoints/B1_text__seed1.pt` 4cb597117bf8e4450bfb64724b6314695ae4125c7ef63d00c128e92835c4cd1c
* `results/final/checkpoints/B1_text__seed2.pt` 9bbfccfaa97bd3c415b8fa07abec69f30c04dea49f4da60e558e48309a163606
* `results/final/checkpoints/B1_text__seed3.pt` 9440ee9f348cf175abb6c1d2cc08b98c1fc54dbacf4cc7667ff4196a93b6ccd3
* `results/final/checkpoints/B1_text__seed4.pt` c6d5d27b76bbd58adc5d4b4b94dcb246b2ec7f3158107fe252a0e23f642037a9
* `results/final/checkpoints/B1_video__seed0.pt` 8786eb8c9a73c0f9b86b39e608b8565033f10d206a01cdacab1c7cb2f9accbce
* `results/final/checkpoints/B1_video__seed1.pt` 4ddfe7eb708f24b5805835a16a19eb48ce6f9ac11614face80256f0c9a3845da
* `results/final/checkpoints/B1_video__seed2.pt` e06068783afb609ed33b190fb65b8c281209dc053f9b31af5fd952865ffe6d28
* `results/final/checkpoints/B1_video__seed3.pt` 0fde7521b06bdd53b50c1a06fa93a73f74ea78f7fff0dadbd16a72453b8ef14c
* `results/final/checkpoints/B1_video__seed4.pt` 7359e2b2d72aa142e886e4b4b012bfe5224b27b206f10d8080b5edaf93c03b6a
* `results/final/checkpoints/B2_early__seed0.pt` 1959d0374bbd7ba7915f65c9c0c450dceeba78ecf7caa8a2573426c03c0f0290
* `results/final/checkpoints/B2_early__seed1.pt` 5585ad0136c03ee154285d2a3b95faf5d88461e613919b9cb0f0b93b35c4d8f2
* `results/final/checkpoints/B2_early__seed2.pt` d5bd86ad04e1d9683bde63fc876977fb2e3b1de2fcb1d2cf58cd6516256a57b8
* `results/final/checkpoints/B2_early__seed3.pt` e0f0a62ace86ae92e4bf5d205dc15fea85b082616fae30eca0d16e2078772df5
* `results/final/checkpoints/B2_early__seed4.pt` f55bf010a49a0b0aecbff5496f2ef82952ce72f257c23c5ce48ca6596f275568
* `results/final/checkpoints/B4__seed0.pt` a43b9420e92011121dd7a37abbb06e876bf100e18c804f031c715a5739701949
* `results/final/checkpoints/B4__seed1.pt` 9964507a54597ab54340010f4526adc3f52063418aeb9da504680cc75e2114df
* `results/final/checkpoints/B4__seed2.pt` 5d6d3679b5314c1a08d7f6d85bf11c4795d04adde57de3a3853be0011777eb6d
* `results/final/checkpoints/B4__seed3.pt` 56a14d3dc72daf4b8d6c5d2c8bf7e65fea73f173d4ee9f42b9fabd1536a8de4b
* `results/final/checkpoints/B4__seed4.pt` 6976f0829f64fab2fc1a6d8c82e36997fa0a4449deb52c77ef5f824ead97fb7e
* `results/final/checkpoints/B4_member__seed100.pt` 2df306487416ccc8ab46b32c78ff68e9547a7a1dfa681b130e933b8453c6b82f
* `results/final/checkpoints/B4_member__seed101.pt` 51a3474cc226d4d9abafacd524ab4f2b10122c64619f1fbcd48ec1cc4a1e0494
* `results/final/checkpoints/B4_member__seed102.pt` eb60ff06632c568f4433ec6c296f1d2a421382520f090d7c08eee8f3626cdc70
* `results/final/checkpoints/B4_member__seed103.pt` 3ebd1c0fa0fcf4ae41be3c84b928cda538b0b6b6a59a4403d3a3c323cadac717
* `results/final/checkpoints/B4_member__seed104.pt` 28bdb89c713b1becee7275d6c4a7feafe80f62c307552ee31b292e98b7534430
* `results/final/checkpoints/B4_member__seed200.pt` c2b2907e911257cbf77600a3430b5e45065505087e07f7061fc64d024bded1a2
* `results/final/checkpoints/B4_member__seed201.pt` 4d53200810740f8851de49327a3633f26e52a5011d80ebf0daee4de65c4ff5ae
* `results/final/checkpoints/B4_member__seed202.pt` 057ac6066925d486daab2317fc77faa50d55a5ad91625e969c7c67505c30c18a
* `results/final/checkpoints/B4_member__seed203.pt` a912800b71b7c642268044ceb5f45c46d49b7c1682ee2791747597dbe3ba3074
* `results/final/checkpoints/B4_member__seed204.pt` 131289a817b9495ec96fb9302e07577dd55c235bc23fa2f8760f030f9dee00a7
* `results/final/checkpoints/B4_member__seed300.pt` 7147780e52c314f8189ba666246005a62481d18fcca4cb89f59f2b74d493c6e4
* `results/final/checkpoints/B4_member__seed301.pt` 6591296ddf027fed11e06e3214c59a997ea7243c8abc05324d1df9f0922e56db
* `results/final/checkpoints/B4_member__seed302.pt` 12fceb3237de7d7f8b7e67c0e09a587fd75b9ebe8f4230a71ec1f0298a6fffca
* `results/final/checkpoints/B4_member__seed303.pt` 1502dd43510d190bab918d054423b9e1d41555207e8692c03e14a4bc968262ff
* `results/final/checkpoints/B4_member__seed304.pt` 6e26357d334614b64bafd33b6851aa2c5f78dd0b28f788f71cf2979e4c025f62
* `results/final/checkpoints/B4_member__seed400.pt` 60bb125b2a0f5a9b8c4ba02734f9ad3afdaad32b9fb4b2e1de762057973c47bc
* `results/final/checkpoints/B4_member__seed401.pt` cf460aee37d20e5a459672b63627efb6ee7bcd58776d98a79623cb7fe351655b
* `results/final/checkpoints/B4_member__seed402.pt` 0ce20dc8571d5656591fa603fcab8e2b36544853f4407967fac3e2e41b884070
* `results/final/checkpoints/B4_member__seed403.pt` a85b2e0c70556277e897472dad82e867c42c0d188613fb05f0d59b3a7f70cbeb
* `results/final/checkpoints/B4_member__seed404.pt` 102bd643b7822930817fa645b4df73ecc41b06ef93f1af941246bc9799f0706f
* `results/final/checkpoints/B6_avg__seed0.pt` 51e74886485a2d8039c7b47e9ce743967316dc169866d1f5aceb0444d032315c
* `results/final/checkpoints/B6_avg__seed1.pt` f24eaaa375060a19cf91c14c048a5efbfa90d31deacb7ee0174c86ea1786f8d0
* `results/final/checkpoints/B6_avg__seed2.pt` 4db93240862ad5a5f1392b4a4ad550474d24d1d65a8923ff3ee2b80282130e39
* `results/final/checkpoints/B6_avg__seed3.pt` 1041a857e71d09ff5e0beee02c44d76a385f35c837d53c0b3f932e9e01705039
* `results/final/checkpoints/B6_avg__seed4.pt` df46c7ac22cafa48d6c39aabac2ed167471aff55aa92b1f01fd8d226bfa31a06
* `results/final/checkpoints/B6_ds__seed0.pt` 4b4b191a2843c911ff22dacff05193f7234cebed2699a5f3387b61efded3d64e
* `results/final/checkpoints/B6_ds__seed1.pt` 67972cf9bdc53ed99a663e5ad0d1fe458d337e279436d75b87a39429ae37114e
* `results/final/checkpoints/B6_ds__seed2.pt` 8ae03a22eaead317f1135e4a2971dd6a25769dd1b615ede49bf3b94fd9d8660f
* `results/final/checkpoints/B6_ds__seed3.pt` 409593133ae13a8f40a4288db9c56a7dda64d60e876a82b6ec05aff4ab291f3d
* `results/final/checkpoints/B6_ds__seed4.pt` 5c33666d7d64ab87d7368f559fd6f4aae127ae3b3b2a8896afa5afc253696830
* `results/final/checkpoints/UA-CMT__seed0.pt` 50c44b29eb59a4bd10c036f9d9ea11d09f95c7d6b2ed3833dc6c227c12cfcc37
* `results/final/checkpoints/UA-CMT__seed1.pt` 00474b69b565370301593fd032b834374108de305ede2e6e93a6e466a333af81
* `results/final/checkpoints/UA-CMT__seed2.pt` 4a4ac22d7cb264a47aa55d13b446922eca79f8b3a974a7a48ca4da0b7f31579a
* `results/final/checkpoints/UA-CMT__seed3.pt` 7a33f6dc5584047434c86f6b3d0c1f85ad787b4bb1accff476c8300e23a576be
* `results/final/checkpoints/UA-CMT__seed4.pt` 07a36ca095b50da5914fa2baf5a8f21a8f227fe85bd2be4c7404b103a9ac6f86
* `results/final/runs/B3_late.json` 5e536c2a41ff1266c7b88cd312e999329b09b0e9adb523da76357e24b8f53976
* `results/final/runs/B5_ts__seed0.json` 4e346a8113256864c9472e7cc379ca2176f1c612a2c2049e976180f327ab1af8
* `results/final/runs/B5_ts__seed1.json` 6a1007cad3e83f7bfe6d1516ca145d8fc435dbc4dd757541f35c863f4fa3b666
* `results/final/runs/B5_ts__seed2.json` b8152416e4029c60a82047b92b7e5f5e9ebd0e35905e740b150812ad7731fc4d
* `results/final/runs/B5_ts__seed3.json` 97b11ab2e61fbad6d3fc8151adaef49654bddfd4c07f5c62915c5b8ba3cfbb93
* `results/final/runs/B5_ts__seed4.json` ec4e34782ea5c38d6ecfa9b44bdacaf0ce6d72f81312e642e69add5213149e43
* `results/meld_evidential.py` 1572de28215bbca77d035cc6fa8274e6b2f46af46489a9b4ac5f3b11d0992074
* `results/meld_metrics.py` 29d7c12c5b71efd69d3711afa512ca8a431c926fe7a04463cb6dcb28317560b3
* `results/meld_models.py` 1385310560e7e4182bfedadd3c7f7eaefff653d8a7ae77d6e75b646e5e30a9e3
* `results/meld_stress.py` c98060d46385ba2e119afea3e74b14203ef67398cd09ebeefeedcc5eedae61af
* `results/meld_train.py` 29abda22b2bb420b00e2c2dab44dd2be6a798f684d9dd72db562973d79cedd98
* `results/meld_uacmt.py` 780fcb467cc7479cd1b5bb30ac83e410b32bfdb21cbe97c1aaeaa6c093e184bd
* `results/stress/conditions_test.csv.gz` 6a3bed999d3613e59f0c736756184b79d907cc9fce027cd68c0fc9f5241f9c87
* `results/stress/feature_std.npz` 654ee2427d1dceb86bcc7be1da9eb923370d58ef5edcfe10f65376961e806c5c
