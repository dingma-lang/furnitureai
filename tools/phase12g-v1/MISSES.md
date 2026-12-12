# Missed-object inventory

Rows cover the union of misses from either full-image detector, once per admitted instance at each overlap cutoff. Object and photo are pseudonymous identifiers. Use the full IDs in [inventory.json](inventory.json) for the group, mask availability, query IDs, all seven class scores and crop details. Positives are incomplete. Unmatched outputs have no implied negative label.

Max IoU is independent of class. Scores are the highest correct-class probability over suitable boxes on each arm. The rival is the strongest other class on the best 11B correct-class query, which may differ from the highest IoU query. A dash means no query reached the overlap threshold. Bound indicates whether any suitable query could win at 0.15 if its original Chair logit moved within ±1. It ignores suppression and shared parameter constraints. A hit on one side is a recovery or loss relative to the other.

Crop evidence refers to the 20-photo subset and uses unmerged 11B crop queries across all three views. A raw winner has not passed the boundary, score discount or merge checks. The actual 12F merge recovered no missed objects. An empty crop column indicates no 11B miss to investigate or no crop cache.

## IoU ≥ 0.50

| Object | Photo | Source | Max IoU | Original outcome | Original score | 11B outcome | 11B score | 11B rival | Bound | Crop evidence |
|---|---|---|---:|---|---:|---|---:|---|---|---|
| f4e25ec664 | 867830a57e | bed | 0.9831 | NMS | 0.19224 | NMS | 0.19224 | lamp 0.028436 | yes |  |
| 49cf5e0fe1 | 0098ac6492 | chair | 0.3885 | geometry | — | geometry | — | — | no | geometry |
| ae0e09c0dc | 0098ac6492 | chair | 0.1245 | geometry | — | geometry | — | — | no | geometry |
| ce35a84c71 | 0098ac6492 | chair | 0.7772 | confidence | 0.119 | hit | 0.18631 | table 0.062331 | yes |  |
| 54bdf06361 | 38aa85479b | chair | 0.8456 | confidence | 0.078078 | confidence | 0.12429 | desk 0.029535 | yes |  |
| d69c7210cb | 45b8c5399a | chair | 0.9326 | confidence | 0.081082 | confidence | 0.10457 | sofa 0.37949 | no | competition |
| 5534eb1c28 | 585de0100a | chair | 0.8243 | competition | 0.26379 | competition | 0.351 | sofa 0.36184 | yes | competition |
| 1e6967381e | 6d1e76aad8 | chair | 0.9388 | confidence | 0.10429 | hit | 0.20265 | sofa 0.16398 | yes |  |
| ae34642007 | 81c442ae6c | chair | 0.8102 | confidence | 0.030502 | confidence | 0.044727 | table 0.015544 | no |  |
| 4a9094c391 | 92384a8408 | chair | 0.9915 | competition | 0.23758 | competition | 0.24932 | desk 0.30788 | yes | competition |
| 3b72854dc8 | b4a917e3f3 | chair | 0.6569 | confidence | 0.12787 | confidence | 0.10214 | table 0.0367 | yes | confidence |
| 6bbfcc1537 | b4a917e3f3 | chair | 0.7901 | competition | 0.15469 | competition | 0.1971 | sofa 0.25091 | yes | competition |
| 3a6475f546 | c1908b9127 | chair | 0.8431 | hit | 0.26894 | NMS | 0.37065 | cabinet 0.03622 | yes | geometry |
| a52dccd9b8 | c3e5652070 | chair | 0.9513 | competition | 0.31132 | hit | 0.52691 | sofa 0.31321 | yes |  |
| 5ec99e7be9 | c7dee920e8 | chair | 0.9163 | confidence | 0.076684 | hit | 0.16742 | table 0.098079 | yes |  |
| fab49e5137 | c7dee920e8 | chair | 0.5063 | confidence | 8.4639e-06 | confidence | 1.3271e-05 | desk 1.4368e-06 | no | confidence |
| 92e5c2fffe | d603da566a | chair | 0.9317 | confidence | 0.12284 | hit | 0.2242 | table 0.033844 | yes |  |
| dd3c6121a1 | da0c19b32f | chair | 0.8049 | confidence | 0.046725 | confidence | 0.063447 | table 0.0075479 | no | raw winner |
| 8b7d338ef2 | dbfbb8e8b7 | chair | 0.8263 | confidence | 0.089614 | confidence | 0.14751 | sofa 0.043123 | yes | confidence |
| d37eec10bb | f02d7fb342 | chair | 0.9026 | confidence | 0.099996 | confidence | 0.14006 | table 0.015604 | yes |  |
| d67de2a61d | 1b706f58a0 | sofa | 0.7898 | confidence | 0.051368 | confidence | 0.051368 | bed 0.021004 | no | confidence |
| 37ac89953d | 58354716a0 | sofa | 0.9289 | confidence | 0.11931 | confidence | 0.11931 | bed 0.36489 | no |  |
| 08e5aab79c | 6d1e76aad8 | sofa | 0.8364 | confidence | 0.088978 | confidence | 0.088978 | chair 0.080411 | no | confidence |
| 03fa03db59 | 81c442ae6c | sofa | 0.9481 | confidence | 0.029312 | confidence | 0.029312 | table 0.010777 | no |  |
| f9111fcfbf | ef2d275e08 | sofa | 0.9299 | confidence | 0.043855 | confidence | 0.043855 | chair 0.34164 | no |  |
| 3d945a6f19 | 7c75ed94c4 | table | 0.9582 | confidence | 0.1499 | confidence | 0.1499 | desk 0.037327 | no | raw winner |
| e7a46ffe7c | ca8d8609e5 | table | 0.8817 | competition | 0.21684 | competition | 0.21684 | desk 0.2602 | no |  |

## IoU ≥ 0.75

| Object | Photo | Source | Max IoU | Original outcome | Original score | 11B outcome | 11B score | 11B rival | Bound | Crop evidence |
|---|---|---|---:|---|---:|---|---:|---|---|---|
| 347a1fc8b3 | 4808a622d1 | bed | 0.8680 | confidence | 0.12842 | confidence | 0.12842 | table 0.01401 | no |  |
| 350976f35c | 54b50c9ade | bed | 0.9317 | confidence | 0.13387 | confidence | 0.13387 | sofa 0.0098218 | no |  |
| 5bb818b266 | 58354716a0 | bed | 0.9024 | confidence | 8.7503e-05 | confidence | 8.7503e-05 | sofa 2.9711e-06 | no |  |
| 5f83266708 | 7c6f472b35 | bed | 0.9342 | NMS | 0.24167 | NMS | 0.24167 | sofa 0.018511 | yes |  |
| 4f99e74f8e | 7c75ed94c4 | bed | 0.8400 | confidence | 0.00321 | confidence | 0.00321 | sofa 0.00062146 | no | geometry |
| f4e25ec664 | 867830a57e | bed | 0.9831 | NMS | 0.19224 | NMS | 0.19224 | lamp 0.028436 | yes |  |
| 913cbea80f | a17b6bd527 | bed | 0.8526 | confidence | 0.044431 | confidence | 0.044431 | cabinet 0.0041019 | no | raw winner |
| 49cf5e0fe1 | 0098ac6492 | chair | 0.3885 | geometry | — | geometry | — | — | no | geometry |
| ae0e09c0dc | 0098ac6492 | chair | 0.1245 | geometry | — | geometry | — | — | no | geometry |
| ce35a84c71 | 0098ac6492 | chair | 0.7772 | confidence | 0.119 | hit | 0.18631 | table 0.062331 | yes |  |
| a5f05cf147 | 1b706f58a0 | chair | 0.7973 | confidence | 0.035679 | confidence | 0.033424 | table 0.037047 | no | confidence |
| cde5650538 | 211dfadb5a | chair | 0.7823 | NMS | 0.20882 | NMS | 0.34078 | table 0.037397 | yes | confidence |
| 54bdf06361 | 38aa85479b | chair | 0.8456 | confidence | 0.078078 | confidence | 0.12429 | desk 0.029535 | yes |  |
| d69c7210cb | 45b8c5399a | chair | 0.9326 | confidence | 0.081082 | confidence | 0.10457 | sofa 0.37949 | no | competition |
| 5534eb1c28 | 585de0100a | chair | 0.8243 | competition | 0.26379 | competition | 0.351 | sofa 0.36184 | yes | competition |
| 1e6967381e | 6d1e76aad8 | chair | 0.9388 | confidence | 0.10429 | hit | 0.20265 | sofa 0.16398 | yes |  |
| 711ab25f5e | 7b20c64bb1 | chair | 0.7953 | confidence | 0.004811 | confidence | 0.0092777 | desk 0.0015012 | no |  |
| 05702c46e1 | 7c75ed94c4 | chair | 0.6319 | geometry | — | geometry | — | — | no | confidence |
| 63e20c6d0d | 7c75ed94c4 | chair | 0.9182 | confidence | 0.11576 | NMS | 0.2407 | table 0.022629 | yes | raw winner |
| 887cf86a0e | 7d5e261951 | chair | 0.9526 | confidence | 0.13626 | NMS | 0.28797 | desk 0.10913 | yes |  |
| ae34642007 | 81c442ae6c | chair | 0.8102 | confidence | 0.030502 | confidence | 0.044727 | table 0.015544 | no |  |
| 39d0cbab6b | 911a576f2c | chair | 0.9674 | NMS | 0.23775 | hit | 0.44453 | desk 0.036769 | yes |  |
| 4a9094c391 | 92384a8408 | chair | 0.9915 | competition | 0.23758 | competition | 0.24932 | desk 0.30788 | yes | competition |
| ace90fd4a0 | 9a5236b15e | chair | 0.7967 | confidence | 0.021865 | confidence | 0.050891 | table 0.002673 | no | geometry |
| 3b72854dc8 | b4a917e3f3 | chair | 0.6569 | geometry | — | geometry | — | — | no | confidence |
| 51f1af5dbc | b4a917e3f3 | chair | 0.8004 | confidence | 0.041931 | confidence | 0.079815 | sofa 0.033972 | no | raw winner |
| 6bbfcc1537 | b4a917e3f3 | chair | 0.7901 | confidence | 0.09451 | confidence | 0.094608 | sofa 0.16132 | yes | competition |
| 9a9846d23e | b4a917e3f3 | chair | 0.8422 | confidence | 0.13017 | NMS | 0.25808 | desk 0.010052 | yes | raw winner |
| ae91f42e53 | b4a917e3f3 | chair | 0.8757 | NMS | 0.22919 | NMS | 0.42363 | table 0.033274 | yes | raw winner |
| 3a6475f546 | c1908b9127 | chair | 0.8431 | NMS | 0.17106 | NMS | 0.21741 | table 0.044101 | yes | geometry |
| 742b69ea71 | c1908b9127 | chair | 0.6732 | geometry | — | geometry | — | — | no | raw winner |
| 53733e162a | c3e5652070 | chair | 0.6640 | geometry | — | geometry | — | — | no | confidence |
| a52dccd9b8 | c3e5652070 | chair | 0.9513 | competition | 0.31132 | hit | 0.52691 | sofa 0.31321 | yes |  |
| 5ec99e7be9 | c7dee920e8 | chair | 0.9163 | confidence | 0.076684 | hit | 0.16742 | table 0.098079 | yes |  |
| fab49e5137 | c7dee920e8 | chair | 0.5063 | geometry | — | geometry | — | — | no | geometry |
| 92e5c2fffe | d603da566a | chair | 0.9317 | confidence | 0.12284 | hit | 0.2242 | table 0.033844 | yes |  |
| 2b42bd1976 | da0c19b32f | chair | 0.8133 | NMS | 0.16452 | NMS | 0.28379 | table 0.022329 | yes | geometry |
| ba5d3ffa5d | da0c19b32f | chair | 0.7878 | confidence | 0.042009 | confidence | 0.053823 | table 0.0066411 | no | confidence |
| dd3c6121a1 | da0c19b32f | chair | 0.8049 | confidence | 0.046725 | confidence | 0.063447 | table 0.0075479 | no | raw winner |
| ee83560ea8 | da0c19b32f | chair | 0.8708 | confidence | 0.010818 | confidence | 0.015083 | table 0.013172 | no | geometry |
| 8b7d338ef2 | dbfbb8e8b7 | chair | 0.8263 | confidence | 0.0010859 | confidence | 0.0019386 | desk 0.00037703 | no | confidence |
| d37eec10bb | f02d7fb342 | chair | 0.9026 | confidence | 0.099996 | confidence | 0.13464 | table 0.15948 | yes |  |
| 96739ec8e9 | 122968b591 | desk | 0.8195 | confidence | 0.10358 | confidence | 0.10358 | table 0.031777 | no |  |
| 67e1f2bbd1 | 0098ac6492 | sofa | 0.7722 | confidence | 4.0064e-05 | confidence | 4.0064e-05 | table 3.0718e-05 | no | confidence |
| d67de2a61d | 1b706f58a0 | sofa | 0.7898 | confidence | 0.051368 | confidence | 0.051368 | bed 0.021004 | no | geometry |
| a518c9f920 | 4808a622d1 | sofa | 0.8937 | confidence | 0.11417 | confidence | 0.11417 | chair 0.057296 | no |  |
| 37ac89953d | 58354716a0 | sofa | 0.9289 | confidence | 0.11931 | confidence | 0.11931 | bed 0.36489 | no |  |
| 08e5aab79c | 6d1e76aad8 | sofa | 0.8364 | confidence | 0.0037362 | confidence | 0.0037362 | chair 0.0068456 | no | confidence |
| 03fa03db59 | 81c442ae6c | sofa | 0.9481 | confidence | 0.029312 | confidence | 0.029312 | table 0.010777 | no |  |
| b84880232c | 9a5236b15e | sofa | 0.8128 | confidence | 0.036016 | confidence | 0.036016 | chair 0.014534 | no | confidence |
| 99849b0c1d | dbfbb8e8b7 | sofa | 0.8360 | confidence | 0.020023 | confidence | 0.020023 | chair 0.01092 | no | geometry |
| b6758cd56c | e39c1306d5 | sofa | 0.8500 | confidence | 1.2073e-07 | confidence | 1.2073e-07 | lamp 5.8505e-07 | no |  |
| f9111fcfbf | ef2d275e08 | sofa | 0.9299 | confidence | 0.043855 | confidence | 0.043855 | chair 0.34164 | no |  |
| 71ceecd990 | 77284f2756 | table | 0.6984 | geometry | — | geometry | — | — | no | confidence |
| 3d945a6f19 | 7c75ed94c4 | table | 0.9582 | confidence | 0.1499 | confidence | 0.1499 | desk 0.037327 | no | raw winner |
| f6f78d67a6 | 9a5236b15e | table | 0.9585 | confidence | 0.0367 | confidence | 0.0367 | desk 0.018905 | no | confidence |
| e7a46ffe7c | ca8d8609e5 | table | 0.8817 | competition | 0.21684 | competition | 0.21684 | desk 0.2602 | no |  |
