from country_stats import read_data, top_gdp, top_life, top_density, avg_pop, summary

def main() -> None:
    filename = "world-data-2023.csv"
    data = read_data(filename)

    # Summary Information
    print("Summary of Columns")
    print(summary(data))
    print()

    # Top 5 by GDP
    gdp_result, gdp_count = top_gdp(data)
    print(f"Top 5 Countries by GDP (Valid entries: {gdp_count})")
    for name, value in gdp_result:
        print(f"- {name}: ${value}")
    print()

    # Top 5 by Life Expectancy
    life_result, life_count = top_life(data)
    print(f"Top 5 Countries by Life Expectancy (Valid entries: {life_count})")
    for name, value in life_result:
        print(f"- {name}: {value} years")
    print()

    # Top 5 by Population Density
    density_result, density_count = top_density(data)
    print(f"Top 5 Countries by Population Density (Valid entries: {density_count})")
    for name, value in density_result:
        print(f"- {name}: {value} people/km²")
    print()

    # Average Population
    avg_str, total_pop, count_pop, avg_pop_val = avg_pop(data)
    print(f"Average Population")
    print(f"- Total population: {total_pop:,}")
    print(f"- Number of valid countries: {count_pop}")
    print(f"- Average population: {avg_str} people")

if __name__ == "__main__":
    main()
