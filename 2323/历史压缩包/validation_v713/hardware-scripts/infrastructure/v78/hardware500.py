import hardware77 as main_suite
import hardware_edge as edge_suite

main_cases = main_suite.cases
def combined_cases():
    yield from main_cases()
    yield from edge_suite.cases()
assert len(list(combined_cases())) == 500
main_suite.cases = combined_cases
if __name__ == '__main__':
    main_suite.main()
