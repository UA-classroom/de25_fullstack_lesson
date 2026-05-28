# Dataset comparison for MYH approval prediction

This analysis compares the datasets in `lectures/l12/dataset` for the approved versus rejected prediction task.

## Recommendation

The best dataset for the lesson is `myh_applications_for_ml.parquet`.

Why:

- It has one row per application after harmonization.
- It is reproducible from the raw MYH Excel files.
- It uses the English lesson schema expected by the notebook and apps.
- It keeps the useful pre-decision fields while making leakage columns easy to exclude.

The best raw model score in this comparison came from `myh_applications_for_ml.parquet` using `lesson_extra_trees` with ROC AUC 0.736. That score is useful, but it is not the only criterion. For teaching, reproducibility and clear feature provenance matter more than a tiny metric difference.

## Summary table

```text
                           dataset  format  rows columns modeling_rows                                   source_years target_positive_rate duplicate_key_rate covered_lesson_features average_lesson_feature_missing_rate leakage_column_count                 engineered_rate_columns            evaluation_split    best_test_model       best_test_feature_mode best_test_roc_auc best_test_balanced_accuracy recommendation_score recommendation_rank
   myh_applications_for_ml.parquet parquet  9843      26          9843 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025               0.3585                0.0                      13                              0.1154                    4                                         train_before_2025_test_2025 lesson_extra_trees standardized_lesson_features            0.7357                      0.6678   2.2837858823529413                   1
       myh_applications_for_ml.csv     csv  9843      26          9843 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025               0.3585                0.0                      13                              0.1154                    4                                         train_before_2025_test_2025 lesson_extra_trees standardized_lesson_features            0.7357                      0.6678    2.023785882352941                   2
myh_applications_2018_2025.parquet parquet  9843      38          9843 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025               0.3585                0.0                      13                              0.1458                   11                                         train_before_2025_test_2025 lesson_extra_trees standardized_lesson_features             0.732                      0.6622   1.9520658823529413                   3
          curated_applications.csv     csv  9983      26          9982 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025               0.3597              0.014                      12                              0.1605                    3                                         train_before_2025_test_2025 lesson_extra_trees standardized_lesson_features            0.7344                      0.6671   1.9282823529411763                   4
            ml_features_export.csv     csv 15115      20         15115                                   2014 to 2025               0.3446                0.0                       7                              0.4306                    1 area_ewm_rate, provider_area_prior_rate train_before_2025_test_2025 native_extra_trees          native_safe_columns             0.713                      0.6534    1.213284705882353                   5
```

## Model result table

```text
                     model            roc_auc  balanced_accuracy                 f1          precision             recall                       split                 feature_mode                            dataset
        lesson_extra_trees 0.7344071785819359  0.667097465641155 0.5835240274599542 0.6189320388349514  0.551948051948052 train_before_2025_test_2025 standardized_lesson_features           curated_applications.csv
lesson_logistic_regression 0.7163286320706571 0.6482053545160341 0.5634118967452301  0.585081585081585 0.5432900432900433 train_before_2025_test_2025 standardized_lesson_features           curated_applications.csv
        native_extra_trees 0.7125895371387744 0.6463981002815955 0.5552995391705069 0.5935960591133005 0.5216450216450217 train_before_2025_test_2025          native_safe_columns           curated_applications.csv
native_logistic_regression 0.6996925866551387 0.6417748917748918  0.564983888292159 0.5607675906183369 0.5692640692640693 train_before_2025_test_2025          native_safe_columns           curated_applications.csv
        native_extra_trees 0.7130070990874315 0.6534428175702414 0.5757906215921483 0.5802197802197803 0.5714285714285714 train_before_2025_test_2025          native_safe_columns             ml_features_export.csv
        lesson_extra_trees 0.7120567567243468 0.6447398400306987 0.5575620767494357 0.5825471698113207 0.5346320346320347 train_before_2025_test_2025 standardized_lesson_features             ml_features_export.csv
native_logistic_regression  0.689629276540634 0.6326222254200093  0.551948051948052  0.551948051948052  0.551948051948052 train_before_2025_test_2025          native_safe_columns             ml_features_export.csv
lesson_logistic_regression 0.6686168171625235 0.6189456895828087 0.5429769392033543 0.5264227642276422 0.5606060606060606 train_before_2025_test_2025 standardized_lesson_features             ml_features_export.csv
        lesson_extra_trees 0.7320439256034824 0.6622267390965452 0.5763490241102182 0.6136919315403423 0.5432900432900433 train_before_2025_test_2025 standardized_lesson_features myh_applications_2018_2025.parquet
        native_extra_trees 0.7176044177429219 0.6485052343778106 0.5603644646924829 0.5913461538461539 0.5324675324675324 train_before_2025_test_2025          native_safe_columns myh_applications_2018_2025.parquet
lesson_logistic_regression 0.7146499622261395 0.6515361369932007 0.5669291338582677 0.5901639344262295 0.5454545454545454 train_before_2025_test_2025 standardized_lesson_features myh_applications_2018_2025.parquet
native_logistic_regression  0.700576201268722 0.6414541137532828 0.5668789808917197            0.55625  0.577922077922078 train_before_2025_test_2025          native_safe_columns myh_applications_2018_2025.parquet
        lesson_extra_trees 0.7357343718147042 0.6677669053015314 0.5816917728852838 0.6259351620947631 0.5432900432900433 train_before_2025_test_2025 standardized_lesson_features        myh_applications_for_ml.csv
lesson_logistic_regression 0.7157052319794702 0.6522286577688239 0.5675675675675675 0.5915492957746479 0.5454545454545454 train_before_2025_test_2025 standardized_lesson_features        myh_applications_for_ml.csv
        native_extra_trees  0.714018898921946 0.6459510019066805 0.5560640732265446 0.5898058252427184  0.525974025974026 train_before_2025_test_2025          native_safe_columns        myh_applications_for_ml.csv
native_logistic_regression  0.703115444112674 0.6444400474871389  0.567741935483871 0.5641025641025641 0.5714285714285714 train_before_2025_test_2025          native_safe_columns        myh_applications_for_ml.csv
        lesson_extra_trees 0.7357343718147042 0.6677669053015314 0.5816917728852838 0.6259351620947631 0.5432900432900433 train_before_2025_test_2025 standardized_lesson_features    myh_applications_for_ml.parquet
lesson_logistic_regression 0.7157052319794702 0.6522286577688239 0.5675675675675675 0.5915492957746479 0.5454545454545454 train_before_2025_test_2025 standardized_lesson_features    myh_applications_for_ml.parquet
        native_extra_trees  0.714018898921946 0.6459510019066805 0.5560640732265446 0.5898058252427184  0.525974025974026 train_before_2025_test_2025          native_safe_columns    myh_applications_for_ml.parquet
native_logistic_regression  0.703115444112674 0.6444400474871389  0.567741935483871 0.5641025641025641 0.5714285714285714 train_before_2025_test_2025          native_safe_columns    myh_applications_for_ml.parquet
```

## Notes

- `ml_features_export.csv` is convenient for quick modeling, but it lacks several human-readable fields and contains engineered rate columns whose construction should be explained before using them in class.
- `myh_applications_2018_2025.parquet` is strong and compact, but it contains many post-decision fields. Those fields must be filtered before training.
- `curated_applications.csv` is readable, but it has duplicate application keys and weaker type preservation than parquet.
- `myh_applications_for_ml.csv` and `myh_applications_for_ml.parquet` contain the same harmonized lesson table. The parquet version is preferable because it preserves data types better and is smaller.