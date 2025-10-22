import great_expectations as ge
from typing import Tuple, List

def validate_data(df) -> Tuple[bool, List[str]]:
    # This method validates data integrity, business logic constraints, and statistical properties

    print('Starting data validation with Great Expectations...')

    #convert pandas DataFrame to Great Expectations datase
    ge_df = ge.dataset.PandasDataset(df)

    print('Validating schema and required columns ...')

    #customer identifier must exist(required for business operations)
    ge_df.expect_column_to_exist('CustomerId')
    ge_df.expect_column_to_exist('Surname')
    ge_df.expect_column_values_to_not_be_null('CustomerId')

    #some important geographical features
    ge_df.expect_column_to_exist('Gender')
    ge_df.expect_column_to_exist('Age')
    ge_df.expect_column_to_exist('CreditScore')
    ge_df.expect_column_to_exist('Geography')
    ge_df.expect_column_to_exist('Tenure')
    ge_df.expect_column_to_exist('Balance')
    ge_df.expect_column_to_exist('Complain')
    ge_df.expect_column_to_exist('Exited')
    ge_df.expect_column_to_exist('HasCrCard')
    ge_df.expect_column_to_exist('IsActiveMember')
    ge_df.expect_column_to_exist('NumOfProducts')
    ge_df.expect_column_to_exist('EstimatedSalary')
    ge_df.expect_column_to_exist('Satisfaction Score')
    ge_df.expect_column_to_exist('Card Type')
    ge_df.expect_column_to_exist('Point Earned')

    #Gender, Geography, Card Type must be one of the expected values
    ge_df.expect_column_values_to_be_in_set('Gender',['Male','Female'])
    ge_df.expect_column_values_to_be_in_set('Geography',['France','Spain','Germany'])
    ge_df.expect_column_values_to_be_in_set('Card Type',['DIAMOND','GOLD','SILVER', 'PLATINUM'])

    #Yes/ No values have valid values - > 1 / 0
    ge_df.expect_column_values_to_be_in_set('Complain',[1,2])
    ge_df.expect_column_values_to_be_in_set('Exited',[1,2])
    ge_df.expect_column_values_to_be_in_set('HasCrCard',[1,2])
    ge_df.expect_column_values_to_be_in_set('IsActiveMember',[1,2])

    #numerical range
    ge_df.expect_column_values_to_be_between('Satisfaction Score',min_value = 1, max_value = 5)
    ge_df.expect_column_values_to_be_between('Tenure',min_value = 0, max_value = 10)
    ge_df.expect_column_values_to_be_between('NumOfProducts',min_value = 1, max_value = 4)

    #financials

    ge_df.expect_column_values_to_be_between('Point Earned',min_value = 0)
    ge_df.expect_column_values_to_be_between('EstimatedSalary',min_value = 0)
    ge_df.expect_column_values_to_be_between('CreditScore',min_value = 0)
    ge_df.expect_column_values_to_be_between('Balance',min_value = 0)


    ge_df.expect_column_values_to_not_be_null('CustomerId')
    ge_df.expect_column_values_to_not_be_null('Balance')
    ge_df.expect_column_values_to_not_be_null('Surname')


    #Run validation suide
    results = ge_df.validate()


    failed_expectations = []
    for r in results['results']:
        if not r['success']:
            expectation_type = r['expectation_config']['expectation_type']
            failed_expectations.append(expectation_type)

    #print validation results
    total_checks = len(results['results'])
    passed_checks = sum(1 for r in results['results'] if r['success'])
    failed_checks = total_checks - passed_checks

    if results['success']:
        print(f'Data validation PASSED: {passed_checks}/{total_checks} checks successful')
    else:
        print(f'Data validation FAILED: {failed_checks}/{total_checks} checks failed')
        print(f'Failed expectation: {failed_expectations}')

    return results['success'], failed_expectations




