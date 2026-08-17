# FinRisk — Phase 1 Data Dictionary

Every dtype and null rate in this document was computed by DuckDB against the actual loaded CSVs (see `data/interim/schema_inspection.json`), not assumed. Column *descriptions* are Home Credit's own official documentation (`data/raw/HomeCredit_columns_description.csv`, included in the Kaggle competition download) — quoted, not paraphrased from memory.

`application_test.csv` has the same 121 columns as `application_train.csv` minus `TARGET` (verified empirically — see PHASE_1_VALIDATION.md); it is not repeated below.


## `application_train.csv` -> `application_train`

307,511 rows, 122 columns (verified). 0 exact duplicate rows. Primary key candidate: `['SK_ID_CURR']`, unique: `True`.

| Column | Type | Null rate | Description |
|---|---|---|---|
| SK_ID_CURR | BIGINT | 0.00% | ID of loan in our sample |
| TARGET | BIGINT | 0.00% | Target variable (1 - client with payment difficulties: he/she had late payment more than X days on at least one of the first Y installments of the loan in our sample, 0 - all other cases) |
| NAME_CONTRACT_TYPE | VARCHAR | 0.00% | Identification if loan is cash or revolving |
| CODE_GENDER | VARCHAR | 0.00% | Gender of the client |
| FLAG_OWN_CAR | VARCHAR | 0.00% | Flag if the client owns a car |
| FLAG_OWN_REALTY | VARCHAR | 0.00% | Flag if client owns a house or flat |
| CNT_CHILDREN | BIGINT | 0.00% | Number of children the client has |
| AMT_INCOME_TOTAL | DOUBLE | 0.00% | Income of the client |
| AMT_CREDIT | DOUBLE | 0.00% | Credit amount of the loan |
| AMT_ANNUITY | DOUBLE | 0.00% | Loan annuity |
| AMT_GOODS_PRICE | DOUBLE | 0.09% | For consumer loans it is the price of the goods for which the loan is given |
| NAME_TYPE_SUITE | VARCHAR | 0.42% | Who was accompanying client when he was applying for the loan |
| NAME_INCOME_TYPE | VARCHAR | 0.00% | Clients income type (businessman, working, maternity leave,) |
| NAME_EDUCATION_TYPE | VARCHAR | 0.00% | Level of highest education the client achieved |
| NAME_FAMILY_STATUS | VARCHAR | 0.00% | Family status of the client |
| NAME_HOUSING_TYPE | VARCHAR | 0.00% | What is the housing situation of the client (renting, living with parents, ...) |
| REGION_POPULATION_RELATIVE | DOUBLE | 0.00% | Normalized population of region where client lives (higher number means the client lives in more populated region) |
| DAYS_BIRTH | BIGINT | 0.00% | Client's age in days at the time of application |
| DAYS_EMPLOYED | BIGINT | 0.00% | How many days before the application the person started current employment |
| DAYS_REGISTRATION | DOUBLE | 0.00% | How many days before the application did client change his registration |
| DAYS_ID_PUBLISH | BIGINT | 0.00% | How many days before the application did client change the identity document with which he applied for the loan |
| OWN_CAR_AGE | DOUBLE | 65.99% | Age of client's car |
| FLAG_MOBIL | BIGINT | 0.00% | Did client provide mobile phone (1=YES, 0=NO) |
| FLAG_EMP_PHONE | BIGINT | 0.00% | Did client provide work phone (1=YES, 0=NO) |
| FLAG_WORK_PHONE | BIGINT | 0.00% | Did client provide home phone (1=YES, 0=NO) |
| FLAG_CONT_MOBILE | BIGINT | 0.00% | Was mobile phone reachable (1=YES, 0=NO) |
| FLAG_PHONE | BIGINT | 0.00% | Did client provide home phone (1=YES, 0=NO) |
| FLAG_EMAIL | BIGINT | 0.00% | Did client provide email (1=YES, 0=NO) |
| OCCUPATION_TYPE | VARCHAR | 31.35% | What kind of occupation does the client have |
| CNT_FAM_MEMBERS | DOUBLE | 0.00% | How many family members does client have |
| REGION_RATING_CLIENT | BIGINT | 0.00% | Our rating of the region where client lives (1,2,3) |
| REGION_RATING_CLIENT_W_CITY | BIGINT | 0.00% | Our rating of the region where client lives with taking city into account (1,2,3) |
| WEEKDAY_APPR_PROCESS_START | VARCHAR | 0.00% | On which day of the week did the client apply for the loan |
| HOUR_APPR_PROCESS_START | BIGINT | 0.00% | Approximately at what hour did the client apply for the loan |
| REG_REGION_NOT_LIVE_REGION | BIGINT | 0.00% | Flag if client's permanent address does not match contact address (1=different, 0=same, at region level) |
| REG_REGION_NOT_WORK_REGION | BIGINT | 0.00% | Flag if client's permanent address does not match work address (1=different, 0=same, at region level) |
| LIVE_REGION_NOT_WORK_REGION | BIGINT | 0.00% | Flag if client's contact address does not match work address (1=different, 0=same, at region level) |
| REG_CITY_NOT_LIVE_CITY | BIGINT | 0.00% | Flag if client's permanent address does not match contact address (1=different, 0=same, at city level) |
| REG_CITY_NOT_WORK_CITY | BIGINT | 0.00% | Flag if client's permanent address does not match work address (1=different, 0=same, at city level) |
| LIVE_CITY_NOT_WORK_CITY | BIGINT | 0.00% | Flag if client's contact address does not match work address (1=different, 0=same, at city level) |
| ORGANIZATION_TYPE | VARCHAR | 0.00% | Type of organization where client works |
| EXT_SOURCE_1 | DOUBLE | 56.38% | Normalized score from external data source |
| EXT_SOURCE_2 | DOUBLE | 0.21% | Normalized score from external data source |
| EXT_SOURCE_3 | DOUBLE | 19.83% | Normalized score from external data source |
| APARTMENTS_AVG | DOUBLE | 50.75% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| BASEMENTAREA_AVG | DOUBLE | 58.52% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| YEARS_BEGINEXPLUATATION_AVG | DOUBLE | 48.78% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| YEARS_BUILD_AVG | DOUBLE | 66.50% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| COMMONAREA_AVG | DOUBLE | 69.87% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| ELEVATORS_AVG | DOUBLE | 53.30% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| ENTRANCES_AVG | DOUBLE | 50.35% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| FLOORSMAX_AVG | DOUBLE | 49.76% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| FLOORSMIN_AVG | DOUBLE | 67.85% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| LANDAREA_AVG | DOUBLE | 59.38% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| LIVINGAPARTMENTS_AVG | DOUBLE | 68.36% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| LIVINGAREA_AVG | DOUBLE | 50.19% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| NONLIVINGAPARTMENTS_AVG | DOUBLE | 69.43% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| NONLIVINGAREA_AVG | DOUBLE | 55.18% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| APARTMENTS_MODE | DOUBLE | 50.75% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| BASEMENTAREA_MODE | DOUBLE | 58.52% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| YEARS_BEGINEXPLUATATION_MODE | DOUBLE | 48.78% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| YEARS_BUILD_MODE | DOUBLE | 66.50% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| COMMONAREA_MODE | DOUBLE | 69.87% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| ELEVATORS_MODE | DOUBLE | 53.30% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| ENTRANCES_MODE | DOUBLE | 50.35% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| FLOORSMAX_MODE | DOUBLE | 49.76% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| FLOORSMIN_MODE | DOUBLE | 67.85% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| LANDAREA_MODE | DOUBLE | 59.38% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| LIVINGAPARTMENTS_MODE | DOUBLE | 68.36% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| LIVINGAREA_MODE | DOUBLE | 50.19% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| NONLIVINGAPARTMENTS_MODE | DOUBLE | 69.43% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| NONLIVINGAREA_MODE | DOUBLE | 55.18% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| APARTMENTS_MEDI | DOUBLE | 50.75% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| BASEMENTAREA_MEDI | DOUBLE | 58.52% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| YEARS_BEGINEXPLUATATION_MEDI | DOUBLE | 48.78% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| YEARS_BUILD_MEDI | DOUBLE | 66.50% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| COMMONAREA_MEDI | DOUBLE | 69.87% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| ELEVATORS_MEDI | DOUBLE | 53.30% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| ENTRANCES_MEDI | DOUBLE | 50.35% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| FLOORSMAX_MEDI | DOUBLE | 49.76% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| FLOORSMIN_MEDI | DOUBLE | 67.85% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| LANDAREA_MEDI | DOUBLE | 59.38% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| LIVINGAPARTMENTS_MEDI | DOUBLE | 68.36% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| LIVINGAREA_MEDI | DOUBLE | 50.19% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| NONLIVINGAPARTMENTS_MEDI | DOUBLE | 69.43% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| NONLIVINGAREA_MEDI | DOUBLE | 55.18% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| FONDKAPREMONT_MODE | VARCHAR | 68.39% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| HOUSETYPE_MODE | VARCHAR | 50.18% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| TOTALAREA_MODE | DOUBLE | 48.27% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| WALLSMATERIAL_MODE | VARCHAR | 50.84% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| EMERGENCYSTATE_MODE | BOOLEAN | 47.40% | Normalized information about building where the client lives, What is average (_AVG suffix), modus (_MODE suffix), median (_MEDI suffix) apartment size, common area, living area, age of building, number of elevators, number of entrances, state of the building, number of floor |
| OBS_30_CNT_SOCIAL_CIRCLE | DOUBLE | 0.33% | How many observation of client's social surroundings with observable 30 DPD (days past due) default |
| DEF_30_CNT_SOCIAL_CIRCLE | DOUBLE | 0.33% | How many observation of client's social surroundings defaulted on 30 DPD (days past due) |
| OBS_60_CNT_SOCIAL_CIRCLE | DOUBLE | 0.33% | How many observation of client's social surroundings with observable 60 DPD (days past due) default |
| DEF_60_CNT_SOCIAL_CIRCLE | DOUBLE | 0.33% | How many observation of client's social surroundings defaulted on 60 (days past due) DPD |
| DAYS_LAST_PHONE_CHANGE | DOUBLE | 0.00% | How many days before application did client change phone |
| FLAG_DOCUMENT_2 | BIGINT | 0.00% | Did client provide document 2 |
| FLAG_DOCUMENT_3 | BIGINT | 0.00% | Did client provide document 3 |
| FLAG_DOCUMENT_4 | BIGINT | 0.00% | Did client provide document 4 |
| FLAG_DOCUMENT_5 | BIGINT | 0.00% | Did client provide document 5 |
| FLAG_DOCUMENT_6 | BIGINT | 0.00% | Did client provide document 6 |
| FLAG_DOCUMENT_7 | BIGINT | 0.00% | Did client provide document 7 |
| FLAG_DOCUMENT_8 | BIGINT | 0.00% | Did client provide document 8 |
| FLAG_DOCUMENT_9 | BIGINT | 0.00% | Did client provide document 9 |
| FLAG_DOCUMENT_10 | BIGINT | 0.00% | Did client provide document 10 |
| FLAG_DOCUMENT_11 | BIGINT | 0.00% | Did client provide document 11 |
| FLAG_DOCUMENT_12 | BIGINT | 0.00% | Did client provide document 12 |
| FLAG_DOCUMENT_13 | BIGINT | 0.00% | Did client provide document 13 |
| FLAG_DOCUMENT_14 | BIGINT | 0.00% | Did client provide document 14 |
| FLAG_DOCUMENT_15 | BIGINT | 0.00% | Did client provide document 15 |
| FLAG_DOCUMENT_16 | BIGINT | 0.00% | Did client provide document 16 |
| FLAG_DOCUMENT_17 | BIGINT | 0.00% | Did client provide document 17 |
| FLAG_DOCUMENT_18 | BIGINT | 0.00% | Did client provide document 18 |
| FLAG_DOCUMENT_19 | BIGINT | 0.00% | Did client provide document 19 |
| FLAG_DOCUMENT_20 | BIGINT | 0.00% | Did client provide document 20 |
| FLAG_DOCUMENT_21 | BIGINT | 0.00% | Did client provide document 21 |
| AMT_REQ_CREDIT_BUREAU_HOUR | DOUBLE | 13.50% | Number of enquiries to Credit Bureau about the client one hour before application |
| AMT_REQ_CREDIT_BUREAU_DAY | DOUBLE | 13.50% | Number of enquiries to Credit Bureau about the client one day before application (excluding one hour before application) |
| AMT_REQ_CREDIT_BUREAU_WEEK | DOUBLE | 13.50% | Number of enquiries to Credit Bureau about the client one week before application (excluding one day before application) |
| AMT_REQ_CREDIT_BUREAU_MON | DOUBLE | 13.50% | Number of enquiries to Credit Bureau about the client one month before application (excluding one week before application) |
| AMT_REQ_CREDIT_BUREAU_QRT | DOUBLE | 13.50% | Number of enquiries to Credit Bureau about the client 3 month before application (excluding one month before application) |
| AMT_REQ_CREDIT_BUREAU_YEAR | DOUBLE | 13.50% | Number of enquiries to Credit Bureau about the client one day year (excluding last 3 months before application) |

## `bureau.csv` -> `bureau`

1,716,428 rows, 17 columns (verified). 0 exact duplicate rows. Primary key candidate: `['SK_ID_BUREAU']`, unique: `True`.

| Column | Type | Null rate | Description |
|---|---|---|---|
| SK_ID_CURR | BIGINT | 0.00% | ID of loan in our sample - one loan in our sample can have 0,1,2 or more related previous credits in credit bureau |
| SK_ID_BUREAU | BIGINT | 0.00% | — |
| CREDIT_ACTIVE | VARCHAR | 0.00% | Status of the Credit Bureau (CB) reported credits |
| CREDIT_CURRENCY | VARCHAR | 0.00% | Recoded currency of the Credit Bureau credit |
| DAYS_CREDIT | BIGINT | 0.00% | How many days before current application did client apply for Credit Bureau credit |
| CREDIT_DAY_OVERDUE | BIGINT | 0.00% | Number of days past due on CB credit at the time of application for related loan in our sample |
| DAYS_CREDIT_ENDDATE | DOUBLE | 6.15% | Remaining duration of CB credit (in days) at the time of application in Home Credit |
| DAYS_ENDDATE_FACT | DOUBLE | 36.92% | Days since CB credit ended at the time of application in Home Credit (only for closed credit) |
| AMT_CREDIT_MAX_OVERDUE | DOUBLE | 65.51% | Maximal amount overdue on the Credit Bureau credit so far (at application date of loan in our sample) |
| CNT_CREDIT_PROLONG | BIGINT | 0.00% | How many times was the Credit Bureau credit prolonged |
| AMT_CREDIT_SUM | DOUBLE | 0.00% | Current credit amount for the Credit Bureau credit |
| AMT_CREDIT_SUM_DEBT | DOUBLE | 15.01% | Current debt on Credit Bureau credit |
| AMT_CREDIT_SUM_LIMIT | DOUBLE | 34.48% | Current credit limit of credit card reported in Credit Bureau |
| AMT_CREDIT_SUM_OVERDUE | DOUBLE | 0.00% | Current amount overdue on Credit Bureau credit |
| CREDIT_TYPE | VARCHAR | 0.00% | Type of Credit Bureau credit (Car, cash,...) |
| DAYS_CREDIT_UPDATE | BIGINT | 0.00% | How many days before loan application did last information about the Credit Bureau credit come |
| AMT_ANNUITY | DOUBLE | 71.47% | Annuity of the Credit Bureau credit |

## `bureau_balance.csv` -> `bureau_balance`

27,299,925 rows, 3 columns (verified). 0 exact duplicate rows. Primary key candidate: `['SK_ID_BUREAU', 'MONTHS_BALANCE']`, unique: `True`.

| Column | Type | Null rate | Description |
|---|---|---|---|
| SK_ID_BUREAU | BIGINT | 0.00% | — |
| MONTHS_BALANCE | BIGINT | 0.00% | Month of balance relative to application date (-1 means the freshest balance date) |
| STATUS | VARCHAR | 0.00% | Status of Credit Bureau loan during the month (active, closed, DPD0-30, [C means closed, X means status unknown, 0 means no DPD, 1 means maximal did during month between 1-30, 2 means DPD 31-60, 5 means DPD 120+ or sold or written off ] ) |

## `previous_application.csv` -> `previous_application`

1,670,214 rows, 37 columns (verified). 0 exact duplicate rows. Primary key candidate: `['SK_ID_PREV']`, unique: `True`.

| Column | Type | Null rate | Description |
|---|---|---|---|
| SK_ID_PREV | BIGINT | 0.00% | ID of previous credit in Home credit related to loan in our sample. (One loan in our sample can have 0,1,2 or more previous loan applications in Home Credit, previous application could, but not necessarily have to lead to credit) |
| SK_ID_CURR | BIGINT | 0.00% | ID of loan in our sample |
| NAME_CONTRACT_TYPE | VARCHAR | 0.00% | Contract product type (Cash loan, consumer loan [POS] ,...) of the previous application |
| AMT_ANNUITY | DOUBLE | 22.29% | Annuity of previous application |
| AMT_APPLICATION | DOUBLE | 0.00% | For how much credit did client ask on the previous application |
| AMT_CREDIT | DOUBLE | 0.00% | Final credit amount on the previous application. This differs from AMT_APPLICATION in a way that the AMT_APPLICATION is the amount for which the client initially applied for, but during our approval process he could have received different amount - AMT_CREDIT |
| AMT_DOWN_PAYMENT | DOUBLE | 53.64% | Down payment on the previous application |
| AMT_GOODS_PRICE | DOUBLE | 23.08% | Goods price of good that client asked for (if applicable) on the previous application |
| WEEKDAY_APPR_PROCESS_START | VARCHAR | 0.00% | On which day of the week did the client apply for previous application |
| HOUR_APPR_PROCESS_START | BIGINT | 0.00% | Approximately at what day hour did the client apply for the previous application |
| FLAG_LAST_APPL_PER_CONTRACT | VARCHAR | 0.00% | Flag if it was last application for the previous contract. Sometimes by mistake of client or our clerk there could be more applications for one single contract |
| NFLAG_LAST_APPL_IN_DAY | BIGINT | 0.00% | Flag if the application was the last application per day of the client. Sometimes clients apply for more applications a day. Rarely it could also be error in our system that one application is in the database twice |
| RATE_DOWN_PAYMENT | DOUBLE | 53.64% | Down payment rate normalized on previous credit |
| RATE_INTEREST_PRIMARY | DOUBLE | 99.64% | Interest rate normalized on previous credit |
| RATE_INTEREST_PRIVILEGED | DOUBLE | 99.64% | Interest rate normalized on previous credit |
| NAME_CASH_LOAN_PURPOSE | VARCHAR | 0.00% | Purpose of the cash loan |
| NAME_CONTRACT_STATUS | VARCHAR | 0.00% | Contract status (approved, cancelled, ...) of previous application |
| DAYS_DECISION | BIGINT | 0.00% | Relative to current application when was the decision about previous application made |
| NAME_PAYMENT_TYPE | VARCHAR | 0.00% | Payment method that client chose to pay for the previous application |
| CODE_REJECT_REASON | VARCHAR | 0.00% | Why was the previous application rejected |
| NAME_TYPE_SUITE | VARCHAR | 49.12% | Who accompanied client when applying for the previous application |
| NAME_CLIENT_TYPE | VARCHAR | 0.00% | Was the client old or new client when applying for the previous application |
| NAME_GOODS_CATEGORY | VARCHAR | 0.00% | What kind of goods did the client apply for in the previous application |
| NAME_PORTFOLIO | VARCHAR | 0.00% | Was the previous application for CASH, POS, CAR, |
| NAME_PRODUCT_TYPE | VARCHAR | 0.00% | Was the previous application x-sell o walk-in |
| CHANNEL_TYPE | VARCHAR | 0.00% | Through which channel we acquired the client on the previous application |
| SELLERPLACE_AREA | BIGINT | 0.00% | Selling area of seller place of the previous application |
| NAME_SELLER_INDUSTRY | VARCHAR | 0.00% | The industry of the seller |
| CNT_PAYMENT | DOUBLE | 22.29% | Term of previous credit at application of the previous application |
| NAME_YIELD_GROUP | VARCHAR | 0.00% | Grouped interest rate into small medium and high of the previous application |
| PRODUCT_COMBINATION | VARCHAR | 0.02% | Detailed product combination of the previous application |
| DAYS_FIRST_DRAWING | DOUBLE | 40.30% | Relative to application date of current application when was the first disbursement of the previous application |
| DAYS_FIRST_DUE | DOUBLE | 40.30% | Relative to application date of current application when was the first due supposed to be of the previous application |
| DAYS_LAST_DUE_1ST_VERSION | DOUBLE | 40.30% | Relative to application date of current application when was the first due of the previous application |
| DAYS_LAST_DUE | DOUBLE | 40.30% | Relative to application date of current application when was the last due date of the previous application |
| DAYS_TERMINATION | DOUBLE | 40.30% | Relative to application date of current application when was the expected termination of the previous application |
| NFLAG_INSURED_ON_APPROVAL | DOUBLE | 40.30% | Did the client requested insurance during the previous application |

## `POS_CASH_balance.csv` -> `pos_cash_balance`

10,001,358 rows, 8 columns (verified). 0 exact duplicate rows. Primary key candidate: `['SK_ID_PREV', 'MONTHS_BALANCE']`, unique: `True`.

| Column | Type | Null rate | Description |
|---|---|---|---|
| SK_ID_PREV | BIGINT | 0.00% | ID of previous credit in Home Credit related to loan in our sample. (One loan in our sample can have 0,1,2 or more previous loans in Home Credit) |
| SK_ID_CURR | BIGINT | 0.00% | ID of loan in our sample |
| MONTHS_BALANCE | BIGINT | 0.00% | Month of balance relative to application date (-1 means the information to the freshest monthly snapshot, 0 means the information at application - often it will be the same as -1 as many banks are not updating the information to Credit Bureau regularly ) |
| CNT_INSTALMENT | DOUBLE | 0.26% | Term of previous credit (can change over time) |
| CNT_INSTALMENT_FUTURE | DOUBLE | 0.26% | Installments left to pay on the previous credit |
| NAME_CONTRACT_STATUS | VARCHAR | 0.00% | Contract status during the month |
| SK_DPD | BIGINT | 0.00% | DPD (days past due) during the month of previous credit |
| SK_DPD_DEF | BIGINT | 0.00% | DPD during the month with tolerance (debts with low loan amounts are ignored) of the previous credit |

## `credit_card_balance.csv` -> `credit_card_balance`

3,840,312 rows, 23 columns (verified). 0 exact duplicate rows. Primary key candidate: `['SK_ID_PREV', 'MONTHS_BALANCE']`, unique: `True`.

| Column | Type | Null rate | Description |
|---|---|---|---|
| SK_ID_PREV | BIGINT | 0.00% | ID of previous credit in Home credit related to loan in our sample. (One loan in our sample can have 0,1,2 or more previous loans in Home Credit) |
| SK_ID_CURR | BIGINT | 0.00% | ID of loan in our sample |
| MONTHS_BALANCE | BIGINT | 0.00% | Month of balance relative to application date (-1 means the freshest balance date) |
| AMT_BALANCE | DOUBLE | 0.00% | Balance during the month of previous credit |
| AMT_CREDIT_LIMIT_ACTUAL | BIGINT | 0.00% | Credit card limit during the month of the previous credit |
| AMT_DRAWINGS_ATM_CURRENT | DOUBLE | 19.52% | Amount drawing at ATM during the month of the previous credit |
| AMT_DRAWINGS_CURRENT | DOUBLE | 0.00% | Amount drawing during the month of the previous credit |
| AMT_DRAWINGS_OTHER_CURRENT | DOUBLE | 19.52% | Amount of other drawings during the month of the previous credit |
| AMT_DRAWINGS_POS_CURRENT | DOUBLE | 19.52% | Amount drawing or buying goods during the month of the previous credit |
| AMT_INST_MIN_REGULARITY | DOUBLE | 7.95% | Minimal installment for this month of the previous credit |
| AMT_PAYMENT_CURRENT | DOUBLE | 20.00% | How much did the client pay during the month on the previous credit |
| AMT_PAYMENT_TOTAL_CURRENT | DOUBLE | 0.00% | How much did the client pay during the month in total on the previous credit |
| AMT_RECEIVABLE_PRINCIPAL | DOUBLE | 0.00% | Amount receivable for principal on the previous credit |
| AMT_RECIVABLE | DOUBLE | 0.00% | Amount receivable on the previous credit |
| AMT_TOTAL_RECEIVABLE | DOUBLE | 0.00% | Total amount receivable on the previous credit |
| CNT_DRAWINGS_ATM_CURRENT | DOUBLE | 19.52% | Number of drawings at ATM during this month on the previous credit |
| CNT_DRAWINGS_CURRENT | BIGINT | 0.00% | Number of drawings during this month on the previous credit |
| CNT_DRAWINGS_OTHER_CURRENT | DOUBLE | 19.52% | Number of other drawings during this month on the previous credit |
| CNT_DRAWINGS_POS_CURRENT | DOUBLE | 19.52% | Number of drawings for goods during this month on the previous credit |
| CNT_INSTALMENT_MATURE_CUM | DOUBLE | 7.95% | Number of paid installments on the previous credit |
| NAME_CONTRACT_STATUS | VARCHAR | 0.00% | Contract status (active signed,...) on the previous credit |
| SK_DPD | BIGINT | 0.00% | DPD (Days past due) during the month on the previous credit |
| SK_DPD_DEF | BIGINT | 0.00% | DPD (Days past due) during the month with tolerance (debts with low loan amounts are ignored) of the previous credit |

## `installments_payments.csv` -> `installments_payments`

13,605,401 rows, 8 columns (verified). 0 exact duplicate rows. Primary key candidate: `None`, unique: `None`.

| Column | Type | Null rate | Description |
|---|---|---|---|
| SK_ID_PREV | BIGINT | 0.00% | ID of previous credit in Home credit related to loan in our sample. (One loan in our sample can have 0,1,2 or more previous loans in Home Credit) |
| SK_ID_CURR | BIGINT | 0.00% | ID of loan in our sample |
| NUM_INSTALMENT_VERSION | DOUBLE | 0.00% | Version of installment calendar (0 is for credit card) of previous credit. Change of installment version from month to month signifies that some parameter of payment calendar has changed |
| NUM_INSTALMENT_NUMBER | BIGINT | 0.00% | On which installment we observe payment |
| DAYS_INSTALMENT | DOUBLE | 0.00% | When the installment of previous credit was supposed to be paid (relative to application date of current loan) |
| DAYS_ENTRY_PAYMENT | DOUBLE | 0.02% | When was the installments of previous credit paid actually (relative to application date of current loan) |
| AMT_INSTALMENT | DOUBLE | 0.00% | What was the prescribed installment amount of previous credit on this installment |
| AMT_PAYMENT | DOUBLE | 0.02% | What the client actually paid on previous credit on this installment |
