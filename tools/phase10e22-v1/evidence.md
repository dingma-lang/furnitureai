# Phase 10E.22 evidence

The strongest target column selects the highest target-class sigmoid score among queries overlapping at IoU ≥.50, even if a competitor wins. Best geometry covers all queries. Assignment uses all prepared positives in the photo. Hits require top class, score ≥.15, NMS survival and one-to-one matching. Query IDs are local to each photo and model.

## original · additions

| Record | Best q / IoU | Strongest target q / score | Winner / score | Assignment q / IoU | Hit q / IoU | .75 hit |
|---:|---|---|---|---|---|---|
| 2 | 1882 / 0.9179 | 1881 / 0.435781 | table / 0.435781 | 1881 / 0.9131 | 1881 / 0.9131 | True |
| 8 | 824 / 0.9536 | 824 / 0.227641 | desk / 0.325199 | 824 / 0.9536 | — | False |
| 21 | 1635 / 0.9615 | 1635 / 0.389082 | cabinet / 0.389082 | 1635 / 0.9615 | 1635 / 0.9615 | True |
| 36 | 1855 / 0.8817 | 1907 / 0.216840 | desk / 0.260201 | 1907 / 0.8573 | — | False |
| 43 | 1758 / 0.9430 | 1758 / 0.318379 | table / 0.318379 | 1758 / 0.9430 | 1758 / 0.9430 | True |
| 46 | 1583 / 0.9022 | 1583 / 0.546405 | table / 0.546405 | 1583 / 0.9022 | 1583 / 0.9022 | True |
| 60 | 1539 / 0.6984 | 1535 / 0.222025 | table / 0.222025 | 1539 / 0.6984 | 1535 / 0.5018 | False |
| 61 | 1275 / 0.7488 | 1275 / 0.322739 | table / 0.322739 | 1275 / 0.7488 | 1275 / 0.7488 | False |
| 63 | 1537 / 0.9836 | 1537 / 0.177241 | table / 0.177241 | 1537 / 0.9836 | 1537 / 0.9836 | True |
| 65 | 1927 / 0.9582 | 1689 / 0.149904 | table / 0.149904 | 1689 / 0.9160 | — | False |
| 67 | 2203 / 0.9671 | 2202 / 0.267408 | table / 0.267408 | 2202 / 0.9469 | 2202 / 0.9469 | True |
| 90 | 1312 / 0.9547 | 1126 / 0.377311 | table / 0.377311 | 1126 / 0.9113 | 1126 / 0.9113 | True |
| 91 | 1950 / 0.8781 | 1460 / 0.380701 | table / 0.380701 | 1460 / 0.7965 | 1460 / 0.7965 | True |
| 98 | 874 / 0.9562 | 874 / 0.358690 | table / 0.358690 | 874 / 0.9562 | 874 / 0.9562 | True |
| 105 | 1570 / 0.9585 | 1510 / 0.254787 | table / 0.254787 | 1570 / 0.9585 | 1510 / 0.7229 | False |
| 107 | 1942 / 0.8515 | 1934 / 0.263789 | table / 0.263789 | 1934 / 0.8431 | 1934 / 0.8431 | True |
| 109 | 1249 / 0.9608 | 1250 / 0.380068 | table / 0.380068 | 1250 / 0.9481 | 1250 / 0.9481 | True |

### Direct losses at .15 and the E21 Desk at .10

| Photo | Native target | Class | Cut / IoU | Suppressed q / score / IoU | Retained q / score / IoU | Mutual IoU | E21 pattern |
|---|---|---|---|---|---|---|---|
| 3a71be7ae113e593 | OpenImages:f080fce1eae3ab1c6c91 | chair | 0.15/0.75 | 1747 / 0.16452 / 0.81335 | 1506 / 0.32627 / 0.50306 | 0.60274 | True |
| 5ebc104d9d7f872c | OpenImages:5ef9d2269cb360141993 | bed | 0.15/0.50 | 1277 / 0.19224 / 0.97753 | 2116 / 0.58065 / 0.48866 | 0.50038 | False |
| 5ebc104d9d7f872c | OpenImages:5ef9d2269cb360141993 | bed | 0.15/0.75 | 1277 / 0.19224 / 0.97753 | 2116 / 0.58065 / 0.48866 | 0.50038 | False |
| 988fb6132b97bd38 | OpenImages:116e38ff5a95e74fa046 | chair | 0.15/0.75 | 945 / 0.20882 / 0.75537 | 1064 / 0.38272 / 0.69586 | 0.79208 | True |
| coco2017:000000192403 | LVIS:247156 | bed | 0.15/0.75 | 2595 / 0.24167 / 0.82278 | 3080 / 0.56854 / 0.72838 | 0.71515 | True |
| coco2017:000000421108 | COCO:290042 | chair | 0.15/0.75 | 758 / 0.22919 / 0.87565 | 940 / 0.27601 / 0.58924 | 0.63542 | True |
| coco2017:000000504586 | COCO:314967 | bed | 0.15/0.50 | 1718 / 0.25165 / 0.50234 | 1772 / 0.39432 / 0.43123 | 0.71611 | False |
| coco2017:000000504586 | COCO:1957286 | bed | 0.15/0.75 | 1789 / 0.31923 / 0.84872 | 1772 / 0.39432 / 0.71452 | 0.67619 | True |
| coco2017:000000536923 | COCO:381583 | chair | 0.15/0.75 | 1923 / 0.23775 / 0.96737 | 1987 / 0.25758 / 0.58438 | 0.56967 | True |
| dcbba2e21302e0ad | OpenImages:5fe7ec9f37559c9eb139 | chair | 0.15/0.75 | 2353 / 0.17106 / 0.84306 | 2482 / 0.39379 / 0.44254 | 0.50664 | False |
| coco2017:000000254745 | LVIS:156540 | desk | 0.10/0.75 | 1704 / 0.10358 / 0.77793 | 1956 / 0.51235 / 0.74542 | 0.56445 | True |

## E5 · additions

| Record | Best q / IoU | Strongest target q / score | Winner / score | Assignment q / IoU | Hit q / IoU | .75 hit |
|---:|---|---|---|---|---|---|
| 2 | 1882 / 0.9127 | 1881 / 0.786623 | table / 0.786623 | 1881 / 0.9032 | 1881 / 0.9032 | True |
| 8 | 697 / 0.9441 | 824 / 0.560223 | chair / 0.711331 | 824 / 0.9433 | — | False |
| 21 | 1635 / 0.9630 | 1635 / 0.691810 | cabinet / 0.691810 | 1635 / 0.9630 | 1635 / 0.9630 | True |
| 36 | 1855 / 0.8822 | 1907 / 0.607780 | desk / 0.706899 | 1907 / 0.8769 | — | False |
| 43 | 1758 / 0.9506 | 1758 / 0.748168 | table / 0.748168 | 1758 / 0.9506 | 1758 / 0.9506 | True |
| 46 | 1583 / 0.9011 | 1583 / 0.857171 | desk / 0.862236 | 1583 / 0.9011 | — | False |
| 60 | 1539 / 0.7115 | 1700 / 0.403743 | table / 0.403743 | 1539 / 0.7115 | 1700 / 0.6159 | False |
| 61 | 1275 / 0.7533 | 1275 / 0.779825 | table / 0.779825 | 1275 / 0.7533 | 1275 / 0.7533 | True |
| 63 | 1537 / 0.9792 | 1537 / 0.654232 | table / 0.654232 | 1537 / 0.9792 | 1537 / 0.9792 | True |
| 65 | 1868 / 0.9643 | 1689 / 0.585575 | table / 0.585575 | 1689 / 0.9195 | 1689 / 0.9195 | True |
| 67 | 2203 / 0.9607 | 2202 / 0.768038 | table / 0.768038 | 2202 / 0.9339 | 2202 / 0.9339 | True |
| 90 | 1312 / 0.9652 | 1126 / 0.794385 | desk / 0.828662 | 1126 / 0.9297 | — | False |
| 91 | 1950 / 0.8698 | 1460 / 0.772531 | table / 0.772531 | 1460 / 0.7986 | 1460 / 0.7986 | True |
| 98 | 874 / 0.9591 | 874 / 0.779490 | table / 0.779490 | 874 / 0.9591 | 874 / 0.9591 | True |
| 105 | 1570 / 0.9308 | 1510 / 0.655887 | table / 0.655887 | 1570 / 0.9308 | 1510 / 0.7171 | False |
| 107 | 1934 / 0.8491 | 1934 / 0.713831 | table / 0.713831 | 1934 / 0.8491 | 1934 / 0.8491 | True |
| 109 | 1250 / 0.9653 | 1250 / 0.813461 | table / 0.813461 | 1250 / 0.9653 | 1250 / 0.9653 | True |

### Direct losses at .15 and the E21 Desk at .10

| Photo | Native target | Class | Cut / IoU | Suppressed q / score / IoU | Retained q / score / IoU | Mutual IoU | E21 pattern |
|---|---|---|---|---|---|---|---|
| 3a71be7ae113e593 | OpenImages:f080fce1eae3ab1c6c91 | chair | 0.15/0.75 | 1747 / 0.77184 / 0.81051 | 1506 / 0.89534 / 0.50571 | 0.59319 | True |
| 3a71be7ae113e593 | OpenImages:16f3ddc04b3c2508f09e | chair | 0.15/0.75 | 1376 / 0.77133 / 0.78259 | 1675 / 0.88934 / 0.73198 | 0.81539 | True |
| 988fb6132b97bd38 | OpenImages:116e38ff5a95e74fa046 | chair | 0.15/0.75 | 945 / 0.80333 / 0.76059 | 1064 / 0.93134 / 0.69758 | 0.78422 | True |
| coco2017:000000002270 | COCO:108833 | chair | 0.15/0.75 | 1366 / 0.63737 / 0.85439 | 1541 / 0.87202 / 0.59524 | 0.65614 | True |
| coco2017:000000026221 | COCO:1933550 | chair | 0.15/0.75 | 1727 / 0.55658 / 0.75330 | 1726 / 0.80533 / 0.72652 | 0.92865 | True |
| coco2017:000000074638 | COCO:110534 | chair | 0.15/0.75 | 1096 / 0.69129 / 0.79257 | 1332 / 0.92036 / 0.59738 | 0.56190 | True |
| coco2017:000000074638 | COCO:1604369 | sofa | 0.15/0.75 | 1842 / 0.35488 / 0.75483 | 2205 / 0.63647 / 0.72994 | 0.91615 | True |
| coco2017:000000108375 | COCO:1599116 | chair | 0.15/0.75 | 1572 / 0.28081 / 0.80815 | 1632 / 0.68374 / 0.71869 | 0.86601 | True |
| coco2017:000000165742 | COCO:1604952 | sofa | 0.15/0.75 | 1462 / 0.37806 / 0.86425 | 1521 / 0.83629 / 0.57886 | 0.52082 | True |
| coco2017:000000192403 | LVIS:247156 | bed | 0.15/0.75 | 2595 / 0.74927 / 0.81362 | 3080 / 0.93379 / 0.71717 | 0.71613 | True |
| coco2017:000000192834 | LVIS:112396 | bed | 0.15/0.75 | 1709 / 0.65324 / 0.87832 | 1656 / 0.96371 / 0.57293 | 0.56980 | True |
| coco2017:000000197201 | COCO:114433 | sofa | 0.15/0.75 | 1409 / 0.74410 / 0.90957 | 1346 / 0.84117 / 0.67318 | 0.62632 | True |
| coco2017:000000197201 | COCO:317565 | bed | 0.15/0.75 | 2009 / 0.60463 / 0.91348 | 1771 / 0.95760 / 0.66554 | 0.65115 | True |
| coco2017:000000226611 | COCO:1934921 | chair | 0.15/0.75 | 1265 / 0.81714 / 0.76855 | 1083 / 0.83987 / 0.67327 | 0.52926 | True |
| coco2017:000000421108 | COCO:290042 | chair | 0.15/0.75 | 758 / 0.85208 / 0.86869 | 940 / 0.91244 / 0.59633 | 0.63331 | True |
| coco2017:000000421108 | COCO:1941618 | chair | 0.15/0.75 | 1239 / 0.79566 / 0.84903 | 1301 / 0.94815 / 0.73898 | 0.64620 | True |
| coco2017:000000421108 | COCO:1942808 | chair | 0.15/0.75 | 926 / 0.60113 / 0.81001 | 930 / 0.88243 / 0.61683 | 0.59916 | True |
| coco2017:000000463290 | COCO:2224727 | sofa | 0.15/0.50 | 1632 / 0.50403 / 0.60655 | 1993 / 0.52485 / 0.33371 | 0.54728 | False |
| coco2017:000000504586 | COCO:314967 | bed | 0.15/0.50 | 1718 / 0.73942 / 0.50641 | 1772 / 0.83004 / 0.44273 | 0.72666 | False |
| coco2017:000000504586 | COCO:1957286 | bed | 0.15/0.75 | 1789 / 0.75672 / 0.84044 | 1772 / 0.83004 / 0.69734 | 0.67190 | True |
| coco2017:000000543090 | COCO:106071 | chair | 0.15/0.75 | 1394 / 0.62532 / 0.78446 | 1456 / 0.92684 / 0.66245 | 0.82080 | True |
| coco2017:000000543090 | COCO:1604365 | sofa | 0.15/0.75 | 1112 / 0.46393 / 0.80191 | 1170 / 0.89068 / 0.73758 | 0.91351 | True |
| coco2017:000000543194 | COCO:2223075 | chair | 0.15/0.75 | 1504 / 0.51733 / 0.89225 | 2284 / 0.65013 / 0.62988 | 0.68089 | True |
| dcbba2e21302e0ad | OpenImages:5fe7ec9f37559c9eb139 | chair | 0.15/0.75 | 2353 / 0.76366 / 0.84496 | 2482 / 0.93801 / 0.44792 | 0.51321 | False |

## Individual decisions

A qualifies for the inactive version. B remains ambiguous and protected. C is excluded. Existing is already in E20. Carry denotes an earlier inspection. See [the manifest](manifest.json) for exact native and mask fingerprints.

| # | Photo | Native record | Label | Pass | Outcome | Evidence |
|---:|---|---|---|---|---|---|
| 1 | 12e4c0ed71c75b87 | OpenImages:526cb2c7b932fa544d03 | Kitchen & dining room table | E22 | B | Glass table is real but the box follows the dining set including chair backs and left chair. |
| 2 | 3a71be7ae113e593 | OpenImages:080769cbb6a5df4c1d24 | Kitchen & dining room table | E22 | A | Restaurant table has a distinct square top and pedestal visible through chairs. Foot reaches frame edge. |
| 3 | 3a71be7ae113e593 | OpenImages:9fe841064b2150a80ae7 | Kitchen & dining room table | E22 | B | Right edge cuts through second restaurant table and its base. |
| 4 | 7c3b876233adde13 | OpenImages:eda7ea315e6899509b8b | Nightstand | E22 | C | Pillow leaves only a narrow bedside edge. |
| 5 | 891eb3db70a678e8 | OpenImages:2cf338920efdfd954291 | Table | E22 | C | Sewing supplies cover a top without identifiable support. |
| 6 | 90cb3140198a4085 | OpenImages:0a8aac61aa895af0390c | Table | E22 | C | Dark surface under lamp lacks a visible support. |
| 7 | 93641625fc063e6c | OpenImages:ae36723af11d23a94e61 | Chest of drawers | E22 | C | Under-bed drawers belong to the bed frame. |
| 8 | 93641625fc063e6c | OpenImages:664453e01ba8fbb24713 | Nightstand | E22 | A | White bedside table has its own drawer, basket space and long legs. |
| 9 | 988fb6132b97bd38 | OpenImages:fbc0b8c87930cadff0f1 | Table | E22 | B | Chair hides the distant table support and lower extent. |
| 10 | 98fc5678bc6a942b | OpenImages:ab81661168642cb1493c | Chest of drawers | E22 | B | Multiple connected drawer and base units beneath a continuous counter. |
| 11 | 98fc5678bc6a942b | OpenImages:775573bbe54be640869b | Chest of drawers | E22 | C | Drawer pair under oven lacks a separate enclosure. |
| 12 | 98fc5678bc6a942b | OpenImages:4d8dbf25ad0758ed9016 | Table | E22 | C | One leg and corner do not establish the unit. |
| 13 | 98fc5678bc6a942b | OpenImages:2142bc2c4e28347a9b85 | Cabinetry | E22 | C | Same base bank as 10 with no reliable unit split. |
| 14 | 98fc5678bc6a942b | OpenImages:2329d2476d3cd063bf7e | Cabinetry | E22 | B | Glare near sink obscures separations between high cupboards. |
| 15 | 98fc5678bc6a942b | OpenImages:80e28ce8b56d141cbe1b | Cabinetry | E22 | C | Oven and refrigerator wall includes appliances and several cabinets. |
| 16 | 98fc5678bc6a942b | OpenImages:865a044ced2bd89a7777 | Cupboard | E22 | C | Kitchen-wide span crosses a passage and appliances. |
| 17 | 9afab31afacbba12 | OpenImages:eb85aa27819d388677b0 | Closet | E22 | C | Closet outline repeats the freestanding wardrobe. |
| 18 | 9afab31afacbba12 | OpenImages:cc037d25bc23c3a99b20 | Filing cabinet | E22 | C | Filing subtype conflicts with visible wardrobe doors and repeats its box. |
| 19 | 9afab31afacbba12 | OpenImages:96d50e08129edd3ae246 | Cabinetry | E22 | C | Cabinetry label repeats the wardrobe extent. |
| 20 | 9afab31afacbba12 | OpenImages:b1b12ecd4f2d2da593ec | Cupboard | E22 | C | Cupboard covers the same pair of doors and enclosure. |
| 21 | 9afab31afacbba12 | OpenImages:5714aeacf7acd8b3ad83 | Wardrobe | E22 | A | Single freestanding enclosed wardrobe with crown, both sides, two doors and base fully visible. |
| 22 | a359ca53d4609faa | OpenImages:83097abd53080901ff37 | Nightstand | E22 | B | Mirror-side hotel surface behind chair could be vanity or writing desk. |
| 23 | a359ca53d4609faa | OpenImages:777037c6c58f6db1397e | Table | E22 | C | Same ambiguous vanity surface. |
| 24 | a86c99772420c77e | OpenImages:9414d87c9a4241fd9f99 | Chest of drawers | E22 | C | Native group flag on upper array prevents identifying one enclosure. |
| 25 | a86c99772420c77e | OpenImages:e568b61fa5b597aca912 | Chest of drawers | E22 | C | Native group flag on storage behind stools. |
| 26 | a86c99772420c77e | OpenImages:7c321992a72a847c71b1 | Nightstand | E22 | B | Bedside top and drawer visible but lower boundary lost in shadow beside chair. |
| 27 | a86c99772420c77e | OpenImages:590aa315385fde4a50ef | Table | E22 | C | Duplicate of the dark bedside unit. |
| 28 | a86c99772420c77e | OpenImages:a70653c55bc9943e5f36 | Table | E22 | C | Lamp table top behind chairs lacks identifiable support. |
| 29 | a86c99772420c77e | OpenImages:b8bfbed33e2d33b11e33 | Cabinetry | E22 | B | Over-microwave door pair has unclear separation from adjacent upper panels. |
| 30 | a86c99772420c77e | OpenImages:dc4d04f27ac0e739452f | Cabinetry | E22 | C | Single upper panel next to appliance without enclosing unit. |
| 31 | a86c99772420c77e | OpenImages:7db53a70d1911e5c4d43 | Cabinetry | E22 | C | Small sliver below kitchenette worktop. |
| 32 | a86c99772420c77e | OpenImages:7720785990fcb008f08e | Cabinetry | E22 | C | Narrow overhead front without independent surround. |
| 33 | a86c99772420c77e | OpenImages:1d592085e616a2bac3bc | Cabinetry | E22 | B | Tall stool hides extent of base storage under counter. |
| 34 | bce01b280e7be3c9 | OpenImages:c09a25695cd2f5a9a2c9 | Chest of drawers | E22 | C | Drawer label repeats the open shelf bedside table on the right. |
| 35 | bce01b280e7be3c9 | OpenImages:33862022ba12f7fde35c | Nightstand | E22 | B | Left bedside support obscured by bed and pillow. |
| 36 | bce01b280e7be3c9 | OpenImages:6feb921d43737fff7394 | Nightstand | E22 | A | Right bedside table has a top, drawer, open lower shelf and visible leg frame. |
| 37 | bce01b280e7be3c9 | OpenImages:d487be3d2332804b1852 | Table | E22 | C | Left bedside surface repeats the hidden unit. |
| 38 | bce01b280e7be3c9 | OpenImages:04620b44a15929d760f4 | Table | E22 | C | Generic label repeats right bedside table. |
| 39 | c2ed6ddf764b96d4 | OpenImages:21813f092b98fa1e54fb | Nightstand | E22 | C | Top in front of red chair has no visible support. |
| 40 | c2ed6ddf764b96d4 | OpenImages:5f424f5205ee295cdbc4 | Table | E22 | C | Same unsupported top. |
| 41 | c2ed6ddf764b96d4 | OpenImages:216076a5573cb5fe1daf | Table | E22 | C | Lamp shelf at headboard has no independent table structure visible. |
| 42 | coco2017:000000008114 | COCO:119382 | dining table | E22 | C | Only cloth arc and fruit bowl at near edge. |
| 43 | coco2017:000000008114 | LVIS:123992 | coffee_table | E22 | A | Low square table has distinct front rail and legs between wooden chairs. |
| 44 | coco2017:000000015524 | LVIS:560482 | file_cabinet | carry | B | Only the top/front strip of the under-desk filing unit enters the bottom of the image. Whole-unit boundaries are unresolved. |
| 45 | coco2017:000000026221 | COCO:122965 | dining table | E22 | C | Rear circular top mask omits the support below. |
| 46 | coco2017:000000037367 | COCO:122414 | dining table | E22 | A | Dining table surrounded by chairs has separate legs and apron despite laptop use. Foreleg reaches border. |
| 47 | coco2017:000000074638 | COCO:1960734 | dining table | E22 | B | Tablecloth and near leg at left edge leave the full unit uncertain. |
| 48 | coco2017:000000108375 | COCO:118406 | dining table | carry | B | A restaurant dining surface extends beyond this target amid adjacent tables and diners. Boundaries between units are uncertain. |
| 49 | coco2017:000000108375 | COCO:118542 | dining table | E22 | B | Adjoins restaurant surface 48 with no separable support visible. |
| 50 | coco2017:000000121824 | COCO:119775 | dining table | carry | B | A holiday dining table is obscured by diners, a tablecloth and place settings. Native dining-table geometry stays scoped. |
| 51 | coco2017:000000139326 | LVIS:690786 | cabinet | carry | B | Wooden radio console fills frame. Top, right and bottom clipped. Storage versus appliance housing and unit limits unresolved. |
| 52 | coco2017:000000165742 | COCO:2131237 | dining table | E22 | C | Thin discontinuous patches among laptop and dishes. |
| 53 | coco2017:000000166565 | LVIS:146564 | cabinet | carry | B | Under-desk drawer unit intersects file cabinet 146590 and desk. Lower unit clipped. Preserve both source records. |
| 54 | coco2017:000000166565 | LVIS:146565 | cabinet | carry | B | Rear drawer block overlaps file cabinet 146592. Foreground surface hides lower extent. |
| 55 | coco2017:000000166565 | LVIS:146590 | file_cabinet | E22 | C | Same clipped under-desk drawer block as 146564. |
| 56 | coco2017:000000166565 | LVIS:146591 | file_cabinet | E22 | B | White office block behind screens shows a side but no verifiable enclosed extent. |
| 57 | coco2017:000000166565 | LVIS:146592 | file_cabinet | E22 | C | Same obscured rear block as 146565. |
| 58 | coco2017:000000178671 | COCO:1615580 | dining table | E22 | C | Balcony mask covers only a thin horizontal top. |
| 59 | coco2017:000000192403 | COCO:1958899 | dining table | E22 | B | Hotel wall surface above chair could be desk or ledge. No distinct support. |
| 60 | coco2017:000000195507 | LVIS:1045382 | coffee_table | E22 | A | Slatted low coffee table with visible metal supports around foreground sofa. |
| 61 | coco2017:000000197201 | COCO:120066 | dining table | E22 | A | Round balcony table and curved metal pedestal visible between chairs. |
| 62 | coco2017:000000199688 | COCO:120811 | dining table | E22 | B | Dining top behind chairs lacks clear support within the mask. |
| 63 | coco2017:000000199688 | LVIS:288448 | coffee_table | E22 | A | Woven coffee table has a full leg frame and lower shelf beside couch. |
| 64 | coco2017:000000226611 | COCO:412675 | dining table | E22 | C | Tiny balcony strip omits support. |
| 65 | coco2017:000000226611 | LVIS:1121310 | coffee_table | E22 | A | Glass coffee table has distinct transparent top and vertical supports behind near bedding. |
| 66 | coco2017:000000230617 | COCO:1966394 | dining table | E22 | B | Dining surface runs outside left and lower frame with uncertain extent. |
| 67 | coco2017:000000230617 | LVIS:573469 | coffee_table | E22 | A | Low rectangular table with visible legs in front of red seating. |
| 68 | coco2017:000000231450 | COCO:1091334 | dining table | E22 | B | Narrow work surface near kitchenette may connect to fittings. Support outside mask. |
| 69 | coco2017:000000263212 | COCO:1618388 | dining table | E22 | C | Thin strip behind meeting participants. |
| 70 | coco2017:000000263212 | COCO:1621343 | dining table | E22 | B | Distant blurred cloth and thin post between people cannot establish object limits. |
| 71 | coco2017:000000263212 | COCO:1621919 | dining table | E22 | C | Isolated foreground patches among laptop and place settings. |
| 72 | coco2017:000000263212 | COCO:1966075 | dining table | E22 | C | Left-edge cloth or papers only. |
| 73 | coco2017:000000294698 | COCO:118712 | dining table | E22 | B | Diner and food block the table extent and base. |
| 74 | coco2017:000000294698 | COCO:118781 | dining table | E22 | B | Booth surface partly blocked and difficult to separate from adjacent surface. |
| 75 | coco2017:000000294698 | COCO:1621424 | dining table | E22 | C | Upper surface near 74 lacks distinct separable structure. |
| 76 | coco2017:000000294698 | COCO:2133494 | dining table | E22 | C | Tiny sliver near diner face. |
| 77 | coco2017:000000302240 | LVIS:952119 | cabinet | carry | C | Single overhead cabinet door partly behind person. No enclosed unit extent. |
| 78 | coco2017:000000302240 | LVIS:952120 | cabinet | carry | C | Left door over refrigerator. Neighboring door shares surround. |
| 79 | coco2017:000000302240 | LVIS:952121 | cabinet | carry | C | Right door over refrigerator. Adjacent door and frame excluded. |
| 80 | coco2017:000000302240 | LVIS:952122 | cabinet | carry | C | Single door panel beside head. Shared cabinet boundary missing. |
| 81 | coco2017:000000373101 | COCO:1615931 | dining table | E22 | B | Near edge cuts off table with drinks and leaves continuity with 82 unclear. |
| 82 | coco2017:000000373101 | LVIS:921328 | coffee_table | E22 | B | Intervening chair obscures whether dark surface continues from 81. |
| 83 | coco2017:000000384375 | COCO:1618314 | dining table | E22 | B | Small balcony target partly behind door frame and chairs with unclear support extent. |
| 84 | coco2017:000000384375 | COCO:1961712 | dining table | E22 | C | Hotel surface sliver lacks table support and may belong to desk. |
| 85 | coco2017:000000402655 | COCO:320798 | dining table | E22 | C | Same white block as coffee table 87. |
| 86 | coco2017:000000402655 | COCO:1618287 | dining table | E22 | C | Distant horizontal surface behind couch without support. |
| 87 | coco2017:000000402655 | LVIS:1193097 | coffee_table | E22 | B | Near frame cuts off white block base. Cannot verify table versus ottoman from top. |
| 88 | coco2017:000000421108 | COCO:120544 | dining table | E22 | C | Tiny dark background patch contains no identifiable table structure. |
| 89 | coco2017:000000421108 | COCO:1965315 | dining table | E22 | C | Same wooden coffee table as 91 with a less specific subtype. |
| 90 | coco2017:000000421108 | COCO:1965366 | dining table | E22 | A | Pink play table against wall has its own top and thin legs, partly crossed by folding chair. |
| 91 | coco2017:000000421108 | LVIS:438818 | coffee_table | E22 | A | Low wooden coffee table has apron, shelf and legs beside children. Shoe obscures side and near leg meets edge. |
| 92 | coco2017:000000477263 | COCO:414622 | dining table | E22 | C | Same large restaurant surface shared by diners. |
| 93 | coco2017:000000477263 | LVIS:417673 | table | E22 | B | Dining surface extends out of frame beneath arms and glassware. No clear support. |
| 94 | coco2017:000000479935 | LVIS:408236 | file_cabinet | E22 | B | Chair and desktop hide cabinet base and front boundary beside adjacent storage. |
| 95 | coco2017:000000479935 | LVIS:408237 | file_cabinet | carry | B | The bottom-left edge of the office view shows a sliver of dark storage under the desk. The full unit cannot be identified. |
| 96 | coco2017:000000479935 | LVIS:408238 | file_cabinet | E22 | C | Only upper drawers of narrow filing unit visible over chair. |
| 97 | coco2017:000000489700 | LVIS:1202542 | coffee_table | carry | existing | The low central coffee table is visible between the sofas. The image crops the near end. Retain only the published visible extent. |
| 98 | coco2017:000000489700 | LVIS:1202543 | coffee_table | E22 | A | Round wooden side table beside couch has a distinct scalloped rim and support, partially hidden by arm. |
| 99 | coco2017:000000504586 | COCO:1619800 | dining table | E22 | B | Partial vertical frame and slats coincide with chair, tabletop extent unclear. |
| 100 | coco2017:000000543090 | COCO:121755 | dining table | E22 | C | Foreground cafe surface repeats 103. |
| 101 | coco2017:000000543090 | COCO:1960698 | dining table | E22 | C | Round cafe table top omits pedestal captured by 105. |
| 102 | coco2017:000000543090 | COCO:1961027 | dining table | E22 | C | Same rear cafe surface as 104. |
| 103 | coco2017:000000543090 | LVIS:596783 | coffee_table | E22 | C | Foreground cafe top runs below frame with support entirely missing. |
| 104 | coco2017:000000543090 | LVIS:596784 | coffee_table | E22 | C | Blurred rear strip above couch without legs in mask. |
| 105 | coco2017:000000543090 | LVIS:596785 | coffee_table | E22 | A | Round cafe table with visible central pedestal between patterned chairs, lower extent partly occluded. |
| 106 | coco2017:000000543090 | LVIS:596786 | coffee_table | E22 | B | Very small rear cafe patch behind sofa cannot be separated confidently from seating. |
| 107 | coco2017:000000543194 | COCO:1617903 | dining table | E22 | A | Freestanding low spool used as a table has distinct round top, central support and circular base. |
| 108 | coco2017:000000575837 | COCO:1623189 | dining table | E22 | B | Small round laptop surface has a thin post but its support and attachment are unclear. |
| 109 | coco2017:000000580827 | COCO:2132318 | dining table | E22 | A | Small separate kitchen table through doorway has distinct top and straight legs behind chair. |
| 110 | d794d9f52414c141 | OpenImages:8781846642b5e9ca6b21 | Table | E22 | C | Bed hides lower structure below lamp surface. |
| 111 | dcbba2e21302e0ad | OpenImages:b3d04624b281bb86d4f3 | Kitchen & dining room table | E22 | B | Chairs dominate lower outline and restaurant pedestal disappears below frame. |
| 112 | e671284913c2cb97 | OpenImages:fc50910916530b5c7c79 | Chest of drawers | E22 | B | Left base storage partly hidden behind dining table spans several drawers. |
| 113 | e671284913c2cb97 | OpenImages:3f728427f6e8d4cb027f | Chest of drawers | E22 | B | Right base doors and drawers extend behind stove and unit split is unclear. |
| 114 | e671284913c2cb97 | OpenImages:9e325b9e3b3455c1bde4 | Table | E22 | B | Cloth-covered surface between kitchen chairs has no visible support in target. |
| 115 | e671284913c2cb97 | OpenImages:d0aa2a80d96aa5642696 | Cabinetry | E22 | C | Same left lower storage bank. |
| 116 | e671284913c2cb97 | OpenImages:924c6d754bdf791778c3 | Cabinetry | E22 | B | Three overhead doors share one frame. Cannot establish one cabinet versus adjoining units. |
| 117 | e671284913c2cb97 | OpenImages:5a9cfb8cf274bf695b46 | Cabinetry | E22 | C | Same stove-side storage bank. |
| 118 | e671284913c2cb97 | OpenImages:75a8193f4b1ab6627fca | Cabinetry | E22 | B | Right upper run has multiple panels and reaches image edge with ambiguous unit limits. |
| 119 | e671284913c2cb97 | OpenImages:dbab45fcb655c9f660d8 | Cupboard | E22 | C | Cupboard repeats hidden left base bank. |
| 120 | e671284913c2cb97 | OpenImages:697e5aa1b8334b70566a | Cupboard | E22 | C | Cupboard repeats upper left bank. |
| 121 | e671284913c2cb97 | OpenImages:805b15a381cf1a4dd455 | Cupboard | E22 | C | Cupboard repeats upper right bank. |
| 122 | e671284913c2cb97 | OpenImages:6713ea14439f0f8d8b71 | Cupboard | E22 | C | Cupboard repeats stove-side lower bank. |
