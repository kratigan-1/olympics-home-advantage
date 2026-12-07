# Home Field Advantage at the Olympics
Kelly Ratigan

## The Question

Every few years a country spends billions to host the Olympics. Everyone
assumes the host gets a bump: home crowd, no jet lag, athletes who know
the venues, and extra spots in events just for being the host.

**Do countries actually win more medals when they host?** And if they
do, how big is the bump?

> MY TAKE: As a student athlete, I’ve traveled to three countries on two
> continents this season alone to play, so I know you can never take
> your home court for granted. New facilities, different rims, fewer
> fans and big time changes can all hurt performance. Olympic athletes
> deal with all of that, and for a lot longer than one game. The next
> Summer Olympics are in Los Angeles in 2028, so I used this project to
> see whether the home bump is real and how much it could help Team USA.

## The Data

The data comes from Kaggle: “120 Years of Olympic History: Athletes and
Results” (scraped from sports-reference.com). It has two files:

- `athlete_events.csv`: one row per athlete per event, from Athens 1896
  to Rio 2016 (271,116 rows)
- `noc_regions.csv`: matches each NOC code (like USA, GBR, URS) to a
  country/region

I uploaded both files to my own GitHub repo
([kratigan-1/olympics-home-advantage](https://github.com/kratigan-1/olympics-home-advantage))
so this project reads the data straight from there, and anyone can
render it without downloading anything. `athlete_events.csv` is about 41
MB, which is over GitHub’s 25 MB upload limit, so I compressed it into
`athlete_events.csv.gz` (about 5 MB). pandas can read `.gz` files
directly, so nothing else in the code had to change.

I’m also building a third table myself: which country hosted each
Olympics. That table doesn’t exist in the data, so I’m typing it in.

## Read

``` python
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# Reading the data from my own GitHub repo. athlete_events is compressed (.gz)
# because it's too big for GitHub's uploader, but pandas reads .gz files directly.
athletes = pd.read_csv("https://github.com/kratigan-1/olympics-home-advantage/raw/refs/heads/main/athlete_events%20.csv.gz")
regions = pd.read_csv("https://raw.githubusercontent.com/kratigan-1/olympics-home-advantage/main/noc_regions.csv")

# Checking how big each one is (rows, columns)
print(athletes.shape)
print(regions.shape)

athletes.head()
```

    (271116, 15)
    (230, 3)

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|     | ID  | Name                     | Sex | Age  | Height | Weight | Team           | NOC | Games       | Year | Season | City      | Sport         | Event                            | Medal |
|-----|-----|--------------------------|-----|------|--------|--------|----------------|-----|-------------|------|--------|-----------|---------------|----------------------------------|-------|
| 0   | 1   | A Dijiang                | M   | 24.0 | 180.0  | 80.0   | China          | CHN | 1992 Summer | 1992 | Summer | Barcelona | Basketball    | Basketball Men's Basketball      | NaN   |
| 1   | 2   | A Lamusi                 | M   | 23.0 | 170.0  | 60.0   | China          | CHN | 2012 Summer | 2012 | Summer | London    | Judo          | Judo Men's Extra-Lightweight     | NaN   |
| 2   | 3   | Gunnar Nielsen Aaby      | M   | 24.0 | NaN    | NaN    | Denmark        | DEN | 1920 Summer | 1920 | Summer | Antwerpen | Football      | Football Men's Football          | NaN   |
| 3   | 4   | Edgar Lindenau Aabye     | M   | 34.0 | NaN    | NaN    | Denmark/Sweden | DEN | 1900 Summer | 1900 | Summer | Paris     | Tug-Of-War    | Tug-Of-War Men's Tug-Of-War      | Gold  |
| 4   | 5   | Christine Jacoba Aaftink | F   | 21.0 | 185.0  | 82.0   | Netherlands    | NED | 1988 Winter | 1988 | Winter | Calgary   | Speed Skating | Speed Skating Women's 500 metres | NaN   |

</div>

``` python
# regions is tiny: just NOC code -> region name, plus some notes
regions.head(10)
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|     | NOC | region      | notes                |
|-----|-----|-------------|----------------------|
| 0   | AFG | Afghanistan | NaN                  |
| 1   | AHO | Curacao     | Netherlands Antilles |
| 2   | ALB | Albania     | NaN                  |
| 3   | ALG | Algeria     | NaN                  |
| 4   | AND | Andorra     | NaN                  |
| 5   | ANG | Angola      | NaN                  |
| 6   | ANT | Antigua     | Antigua and Barbuda  |
| 7   | ANZ | Australia   | Australasia          |
| 8   | ARG | Argentina   | NaN                  |
| 9   | ARM | Armenia     | NaN                  |

</div>

Each row in `athletes` is ONE athlete in ONE event. So Michael Phelps
shows up fequently. Also, `Medal` is empty (NaN) for anyone who didn’t
medal, which is most people:

``` python
# dropna=False so it also counts the NaN (no medal) rows
athletes["Medal"].value_counts(dropna=False)
```

    Medal
    NaN       231333
    Gold       13372
    Bronze     13295
    Silver     13116
    Name: count, dtype: int64

## Clean

### Duplicates

``` python
# counting copies of another row?
print(athletes.duplicated().sum())

# Dropping double count people
athletes = athletes.drop_duplicates()
athletes.shape
```

    1385

    (269731, 15)

### Subsetting out stuff that isn’t really the Olympics

Two interesting (unexpected) parts of the raw data:

1.  **Art Competitions**: from 1912 to 1948 they actually gave out
    Olympic medals for painting, sculpture, etc. Not sports, so they’re
    obviously out.
2.  **1906 Summer**: the “Intercalated Games” in Athens. Looked it up,
    the IOC doesn’t count it as an official Olympics, so it’s out too.

``` python
# string time
# The ~ flips it, so this keeps everything that is NOT art.
athletes = athletes[~athletes["Sport"].str.contains("Art Competitions")]

# same: keep every Games that isn't "1906 Summer"
athletes = athletes[athletes["Games"] != "1906 Summer"]

athletes.shape
```

    (265735, 15)

### Strings: checking the Games column

The `Games` column is just Year + Season smashed together (“2016
Summer”). The data already has `Year` and `Season` columns, but I want
to make sure they actually match `Games` before using them for analysis.

``` python
# .str.split(" ") breaks "2016 Summer" into ["2016", "Summer"].
# .str[0] grabs the first piece (year), .str[1] grabs the second (season).
games_year = athletes["Games"].str.split(" ").str[0].astype(int)
games_season = athletes["Games"].str.split(" ").str[1]

#if matches both of these should be 0 mismatches
print((games_year != athletes["Year"]).sum())
print((games_season != athletes["Season"]).sum())
```

    0
    0

## Merge

### Athletes + regions

NOC codes change over time. The Soviet Union was URS, then the Unified
Team (EUN) in 1992, then Russia (RUS). West Germany was FRG, East
Germany was GDR. The `regions` file maps all of those to one modern
region (“Russia”, “Germany”), which is exactly what I need to follow a
country over time.

Left join because `athletes` is my main data and I’m just adding the
region onto it (straight from the merging notes).

``` python
athletes = pd.merge(
    left = athletes,
    right = regions[["NOC", "region"]],
    on = "NOC",
    how = "left"
)

# Did every athlete find a region? 
#Checking which NOCs didn't match.
athletes[athletes["region"].isna()]["NOC"].value_counts()
```

    NOC
    SGP    349
    ROT     12
    TUV      7
    Name: count, dtype: int64

``` python
# SGP is Singapore, but regions.csv spells it SIN, so it didn't match.
# Fixing it with loc (find the rows, set the value) --> hm 1 helps
athletes.loc[athletes["NOC"] == "SGP", "region"] = "Singapore"

# Anything left over (Refugee team, Tuvalu, "Unknown") has no real country,
# so it can't ever be a host anyway. Dropping those rows.
athletes = athletes[athletes["region"].notna()]
athletes.shape
```

    (265716, 16)

### Building my own host table

Every Olympics happened in a city, but the data never says what COUNTRY
that city is in. So I’m making that table myself. The country names have
to match the `region` spelling exactly (“USA” not “United States”, “UK”
not “Great Britain”), or the merge won’t line up.

``` python
# One row per host city. (fair warning - this was a struggle)
# Notes:
# - Moskva = Moscow, Athina = Athens, Roma = Rome, Torino = Turin (the data
#   uses local spellings)
# - Moscow 1980 and Sochi 2014 -> Russia (Soviet Union maps to Russia above)
# - Sarajevo 1984 was in Yugoslavia, which regions.csv maps to "Serbia"
# - Melbourne 1956 had its horse events in Stockholm, so Sweden counts as a
#   host for those
hosts = pd.DataFrame({
    "City": ["Albertville", "Amsterdam", "Antwerpen", "Athina", "Atlanta",
             "Barcelona", "Beijing", "Berlin", "Calgary", "Chamonix",
             "Cortina d'Ampezzo", "Garmisch-Partenkirchen", "Grenoble",
             "Helsinki", "Innsbruck", "Lake Placid", "Lillehammer", "London",
             "Los Angeles", "Melbourne", "Mexico City", "Montreal", "Moskva",
             "Munich", "Nagano", "Oslo", "Paris", "Rio de Janeiro", "Roma",
             "Salt Lake City", "Sankt Moritz", "Sapporo", "Sarajevo", "Seoul",
             "Sochi", "Squaw Valley", "St. Louis", "Stockholm", "Sydney",
             "Tokyo", "Torino", "Vancouver"],
    "host_region": ["France", "Netherlands", "Belgium", "Greece", "USA",
                    "Spain", "China", "Germany", "Canada", "France",
                    "Italy", "Germany", "France",
                    "Finland", "Austria", "USA", "Norway", "UK",
                    "USA", "Australia", "Mexico", "Canada", "Russia",
                    "Germany", "Japan", "Norway", "France", "Brazil", "Italy",
                    "USA", "Switzerland", "Japan", "Serbia", "South Korea",
                    "Russia", "USA", "USA", "Sweden", "Australia",
                    "Japan", "Italy", "Canada"]
})

# Making sure every city in the data is in my table (should print an empty list)
missing = [city for city in athletes["City"].unique() if city not in hosts["City"].values]
print(missing)
```

    []

``` python
# Left join again: athletes stays the focus, I'm adding host_region on by City
athletes = pd.merge(athletes, hosts, on = "City", how = "left")

# New True/False column: is this athlete competing in their home country?
athletes["is_home"] = athletes["region"] == athletes["host_region"]

athletes[["Name", "region", "Games", "City", "host_region", "is_home"]].head()
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|     | Name                     | region      | Games       | City      | host_region | is_home |
|-----|--------------------------|-------------|-------------|-----------|-------------|---------|
| 0   | A Dijiang                | China       | 1992 Summer | Barcelona | Spain       | False   |
| 1   | A Lamusi                 | China       | 2012 Summer | London    | UK          | False   |
| 2   | Gunnar Nielsen Aaby      | Denmark     | 1920 Summer | Antwerpen | Belgium     | False   |
| 3   | Edgar Lindenau Aabye     | Denmark     | 1900 Summer | Paris     | France      | False   |
| 4   | Christine Jacoba Aaftink | Netherlands | 1988 Winter | Calgary   | Canada      | False   |

</div>

## Counting Medals (the tricky part)

If the USA wins basketball gold, all 12 players get a row with “Gold”.
That’s 12 rows, but in the medal table it’s **1** gold medal. If I just
count rows, team sports blow everything up.

Fix: keep only medal winners, then drop duplicates on Games + Event +
region + Medal. That leaves one row per actual medal.

``` python
# Subset to rows where someone actually medaled
medals = athletes[athletes["Medal"].notna()]
print(medals.shape)

# One row per medal, not per athlete
medals = medals.drop_duplicates(subset = ["Games", "Event", "region", "Medal"])
print(medals.shape)
```

    (39158, 18)
    (18534, 18)

``` python
# Medals per country per Games (groupby + size, like the summarizing notes)
country_medals = (
    medals
    .groupby(["Games", "Year", "Season", "region"])
    .size()
    .reset_index(name = "medals")
)

# Sanity check: USA medals at a few recent Summer Games.
# Real medal tables say 2008 = 110, 2012 = 103, 2016 = 121.
country_medals[(country_medals["region"] == "USA") &
               (country_medals["Year"].isin([2008, 2012, 2016])) &
               (country_medals["Season"] == "Summer")]
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|      | Games       | Year | Season | region | medals |
|------|-------------|------|--------|--------|--------|
| 1390 | 2008 Summer | 2008 | Summer | USA    | 110    |
| 1501 | 2012 Summer | 2012 | Summer | USA    | 103    |
| 1612 | 2016 Summer | 2016 | Summer | USA    | 121    |

</div>

The counts match the real medal tables, so the team-sport fix worked.

## Lining Up Every Host

To compare hosts from different eras, I’m lining every host up on the
same timeline. Instead of real years, each Games gets a number based on
when the country hosted:

- **0** = the Games they hosted
- **-1** = the Games right before they hosted, **-2** = two before, etc.
- **+1** = the Games right after, **+2** = two after, etc.

So for the UK, London 2012 is 0, Beijing 2008 is -1, and Rio 2016 is +1.
Once every host is on that timeline, I can average them together.

I’m sticking to the **Summer Games from 1948 on**. The early Olympics
were tiny and mostly home athletes (in St. Louis 1904 the USA won 82% of
all medals because hardly anyone else showed up), so they’d mess up the
averages.

``` python
# Every (Games, host country) pair. drop_duplicates because athletes has
# thousands of rows per Games.
host_games = (
    athletes[["Games", "Year", "Season", "host_region"]]
    .drop_duplicates()
    .sort_values("Year")
)

# Summer, 1948 and later
host_games = host_games[(host_games["Season"] == "Summer") & (host_games["Year"] >= 1948)]

# Melbourne 1956 had its horse events in Stockholm, so Sweden shows up as a
# "host" too. Sweden only hosted the horses, so I'm dropping that row.
host_games = host_games[~((host_games["Year"] == 1956) & (host_games["host_region"] == "Sweden"))]

host_games = host_games.reset_index(drop = True)
host_games
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|     | Games       | Year | Season | host_region |
|-----|-------------|------|--------|-------------|
| 0   | 1948 Summer | 1948 | Summer | UK          |
| 1   | 1952 Summer | 1952 | Summer | Finland     |
| 2   | 1956 Summer | 1956 | Summer | Australia   |
| 3   | 1960 Summer | 1960 | Summer | Italy       |
| 4   | 1964 Summer | 1964 | Summer | Japan       |
| 5   | 1968 Summer | 1968 | Summer | Mexico      |
| 6   | 1972 Summer | 1972 | Summer | Germany     |
| 7   | 1976 Summer | 1976 | Summer | Canada      |
| 8   | 1980 Summer | 1980 | Summer | Russia      |
| 9   | 1984 Summer | 1984 | Summer | USA         |
| 10  | 1988 Summer | 1988 | Summer | South Korea |
| 11  | 1992 Summer | 1992 | Summer | Spain       |
| 12  | 1996 Summer | 1996 | Summer | USA         |
| 13  | 2000 Summer | 2000 | Summer | Australia   |
| 14  | 2004 Summer | 2004 | Summer | Greece      |
| 15  | 2008 Summer | 2008 | Summer | China       |
| 16  | 2012 Summer | 2012 | Summer | UK          |
| 17  | 2016 Summer | 2016 | Summer | Brazil      |

</div>

``` python
# All the Summer years in order, so I can step forward/backward from a host year
summer_years = sorted(country_medals.loc[country_medals["Season"] == "Summer", "Year"].unique())

# Pre-allocating an empty list to collect rows (iteration notes)
timeline_rows = []

# Loop over every host...
for i, row in host_games.iterrows():
    country = row["host_region"]
    spot = summer_years.index(row["Year"])   # where the host year sits in the list

    # ...and over every Games from 3 before to 3 after
    for step in range(-3, 4):
        # skip it if that Games doesn't exist (like 3 after Rio 2016)
        if spot + step < 0 or spot + step >= len(summer_years):
            continue
        year = summer_years[spot + step]

        # This country's medals that year. .sum() gives 0 if they won nothing.
        n_medals = country_medals.loc[(country_medals["region"] == country) &
                                      (country_medals["Season"] == "Summer") &
                                      (country_medals["Year"] == year), "medals"].sum()

        timeline_rows.append({
            "host": country + " " + str(row["Year"]),   # label like "UK 2012"
            "host_year": row["Year"],
            "step": step,
            "medals": n_medals
        })

# Turning the list of dictionaries into a dataframe
timeline = pd.DataFrame(timeline_rows)
timeline.head(10)
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|     | host         | host_year | step | medals |
|-----|--------------|-----------|------|--------|
| 0   | UK 1948      | 1948      | -3   | 20     |
| 1   | UK 1948      | 1948      | -2   | 16     |
| 2   | UK 1948      | 1948      | -1   | 14     |
| 3   | UK 1948      | 1948      | 0    | 23     |
| 4   | UK 1948      | 1948      | 1    | 11     |
| 5   | UK 1948      | 1948      | 2    | 24     |
| 6   | UK 1948      | 1948      | 3    | 20     |
| 7   | Finland 1952 | 1952      | -3   | 25     |
| 8   | Finland 1952 | 1952      | -2   | 19     |
| 9   | Finland 1952 | 1952      | -1   | 18     |

</div>

`timeline` is in long format: one row per host per step. Good for
plotting and groupby.

## Finding 1: Hosts Almost Double Their Medals

``` python
# Average medals across all hosts at each step
avg_timeline = timeline.groupby("step")["medals"].mean().reset_index()
avg_timeline
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|     | step | medals    |
|-----|------|-----------|
| 0   | -3   | 33.555556 |
| 1   | -2   | 31.833333 |
| 2   | -1   | 32.333333 |
| 3   | 0    | 58.500000 |
| 4   | 1    | 39.411765 |
| 5   | 2    | 47.500000 |
| 6   | 3    | 38.000000 |

</div>

``` python
plt.figure(figsize = (9, 5))
sns.lineplot(data = avg_timeline, x = "step", y = "medals", marker = "o",
             linewidth = 2.5, markersize = 9, color = "steelblue")

# Highlighting the host Games in gold
host_avg = avg_timeline.loc[avg_timeline["step"] == 0, "medals"].iloc[0]
plt.scatter(0, host_avg, s = 250, color = "gold", zorder = 5)
plt.text(0.2, host_avg - 3, f"Hosting: {host_avg:.0f} medals", fontsize = 11)

# Labeling the x-axis in words instead of -3, -2, ...
plt.xticks(range(-3, 4), ["3 Games\nbefore", "2 before", "1 before", "HOSTING",
                          "1 after", "2 after", "3 after"])
plt.title("Hosts Win Way More Medals the Year They Host")
plt.xlabel("")
plt.ylabel("Average medals won")
plt.ylim(0, host_avg + 10)   # start at 0 so the jump isn't exaggerated, plus room for the label
plt.show()
```

![](readme_files/figure-commonmark/cell-17-output-1.png)

> MY TAKE: I think the bump is this big because it goes back to the root
> of all athletic performance: you perform best when you can establish a
> routine. Yes, every athlete lives in the same Olympic Village, eats
> the same food and gets the same gear. But home athletes have minimal
> travel, more support in the stands, a better feel for the air and
> conditions, and the added pride of competing for their country in
> front of their country. There’s only so much “leveling of the playing
> field” you can do when some athletes travel an hour to compete for
> gold and others take a 17-hour flight.

## Finding 2: Almost Every Modern Host Gets the Bump (Except One)

Averages can hide stuff, so here’s every host since 1988: medals the
Games **before** hosting vs. the Games they **hosted**.

``` python
# Pivot from long to wide (reshaping notes): one row per host,
# one column for "before" (-1) and one for "hosting" (0)
modern = timeline[(timeline["host_year"] >= 1988) & (timeline["step"].isin([-1, 0]))]

before_vs_host = modern.pivot(index = "host", columns = "step", values = "medals").reset_index()
before_vs_host.columns = ["host", "before", "hosting"]   # nicer names than -1 and 0

# How much did they go up, in percent?
before_vs_host["pct_change"] = ((before_vs_host["hosting"] - before_vs_host["before"])
                                / before_vs_host["before"] * 100).round(0)

before_vs_host = before_vs_host.sort_values("pct_change").reset_index(drop = True)
before_vs_host
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|     | host             | before | hosting | pct_change |
|-----|------------------|--------|---------|------------|
| 0   | USA 1996         | 108    | 101     | -6.0       |
| 1   | Brazil 2016      | 17     | 19      | 12.0       |
| 2   | Greece 2004      | 13     | 16      | 23.0       |
| 3   | UK 2012          | 48     | 65      | 35.0       |
| 4   | Australia 2000   | 41     | 58      | 41.0       |
| 5   | China 2008       | 64     | 100     | 56.0       |
| 6   | South Korea 1988 | 19     | 33      | 74.0       |
| 7   | Spain 1992       | 4      | 22      | 450.0      |

</div>

``` python
# Dumbbell chart: gray dot = before, gold dot = hosting, line connects them
plt.figure(figsize = (9, 5))

for i, row in before_vs_host.iterrows():
    plt.plot([row["before"], row["hosting"]], [i, i], color = "lightgray", linewidth = 3, zorder = 1)

plt.scatter(before_vs_host["before"], before_vs_host.index, color = "gray", s = 120,
            label = "Games before hosting", zorder = 2)
plt.scatter(before_vs_host["hosting"], before_vs_host.index, color = "gold", s = 120,
            label = "Hosting", zorder = 3)

# Writing the % change next to each host
for i, row in before_vs_host.iterrows():
    plt.text(max(row["before"], row["hosting"]) + 3, i, f"{row['pct_change']:+.0f}%",
             va = "center", fontsize = 10)

plt.yticks(before_vs_host.index, before_vs_host["host"])
plt.title("Medals Won: Games Before Hosting vs. Hosting")
plt.xlabel("Medals")
plt.legend(loc = "center right")
plt.xlim(0, 125)   # room for the % labels
plt.show()
```

![](readme_files/figure-commonmark/cell-19-output-1.png)

> MY TAKE: My gut reaction to Spain going from 4 medals to 22 was that
> something is fishy. A jump that big is hard to believe, but it’s hard
> to argue with the results, and the next section helps explain it.
> Spain nearly doubled its team (229 → 422 athletes), and it started a
> major athlete funding program a few years before Barcelona. The USA is
> the interesting one. It actually went down at home. My guess is the US
> was already sending its best athletes everywhere, so there was less
> room to grow.

## Finding 3: Why? Hosts Get to Send a Way Bigger Team

Hosts automatically get spots in a lot of events they’d normally have to
qualify for. So I counted how many athletes each host sent before
vs. when hosting.

``` python
# One row per athlete per Games per country (so an athlete in 5 events counts once)
team_size = (
    athletes
    .drop_duplicates(subset = ["Games", "region", "ID"])
    .groupby(["Year", "Season", "region"])
    .size()
    .reset_index(name = "athletes_sent")
)
team_size = team_size[team_size["Season"] == "Summer"]

# For each modern host, grab team size before (-1) and hosting (0).
# List comprehension + zip from the iteration notes.
before_vs_host["host_region"] = before_vs_host["host"].str.rsplit(" ", n = 1).str[0]   # "South Korea 1988" -> "South Korea"
before_vs_host["host_year"] = before_vs_host["host"].str.rsplit(" ", n = 1).str[1].astype(int)

def athletes_in(country, year):
    return team_size.loc[(team_size["region"] == country) & (team_size["Year"] == year), "athletes_sent"].sum()

before_vs_host["team_before"] = [athletes_in(c, summer_years[summer_years.index(y) - 1])
                                 for c, y in zip(before_vs_host["host_region"], before_vs_host["host_year"])]
before_vs_host["team_hosting"] = [athletes_in(c, y)
                                  for c, y in zip(before_vs_host["host_region"], before_vs_host["host_year"])]

before_vs_host[["host", "team_before", "team_hosting", "before", "hosting"]]
```

<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }
&#10;    .dataframe tbody tr th {
        vertical-align: top;
    }
&#10;    .dataframe thead th {
        text-align: right;
    }
</style>

|     | host             | team_before | team_hosting | before | hosting |
|-----|------------------|-------------|--------------|--------|---------|
| 0   | USA 1996         | 545         | 648          | 108    | 101     |
| 1   | Brazil 2016      | 248         | 462          | 17     | 19      |
| 2   | Greece 2004      | 140         | 426          | 13     | 16      |
| 3   | UK 2012          | 304         | 530          | 48     | 65      |
| 4   | Australia 2000   | 417         | 617          | 41     | 58      |
| 5   | China 2008       | 415         | 633          | 64     | 100     |
| 6   | South Korea 1988 | 175         | 401          | 19     | 33      |
| 7   | Spain 1992       | 229         | 422          | 4      | 22      |

</div>

``` python
# Melt to long format so seaborn can put "before" and "hosting" bars side by side
team_long = before_vs_host.melt(
    id_vars = "host",
    value_vars = ["team_before", "team_hosting"],
    var_name = "when",
    value_name = "athletes"
)
team_long["when"] = team_long["when"].str.replace("team_before", "Games before").str.replace("team_hosting", "Hosting")

plt.figure(figsize = (10, 5))
sns.barplot(data = team_long, x = "host", y = "athletes", hue = "when",
            palette = ["gray", "gold"])
plt.title("Hosts Send Way More Athletes")
plt.xlabel("")
plt.ylabel("Athletes sent")
plt.xticks(rotation = 30)
plt.legend(title = "")
plt.show()
```

![](readme_files/figure-commonmark/cell-21-output-1.png)

> MY TAKE: For athletes on the bubble, an automatic home spot means you
> want to prove yourself even more. Forget that you barely made it. The
> fact is you made it, and you’re in the top 1% of your sport. Competing
> at home just adds more pride and belief. It’s not like these athletes
> were handed an unfair advantage. It’s more like their home country
> gave them the opportunity to compete. The numbers show it too: hosts
> nearly double their teams (Greece tripled), and more athletes means
> more shots at a medal.

## Finding 4: What This Means for LA 2028

``` python
usa = country_medals[(country_medals["region"] == "USA") &
                     (country_medals["Season"] == "Summer") &
                     (country_medals["Year"] >= 1948)]

plt.figure(figsize = (11, 5))
sns.lineplot(data = usa, x = "Year", y = "medals", marker = "o", color = "navy")

# Marking the US home Games
for yr in [1984, 1996]:
    yr_medals = usa.loc[usa["Year"] == yr, "medals"].iloc[0]
    plt.scatter(yr, yr_medals, s = 250, color = "gold", zorder = 5)

plt.annotate("LA 1984\n(Soviet bloc boycotted)", xy = (1984, 174), xytext = (1966, 160),
             arrowprops = dict(arrowstyle = "->"))
plt.annotate("Atlanta 1996\n(no bump)", xy = (1996, 101), xytext = (1998, 140),
             arrowprops = dict(arrowstyle = "->"))
# The US boycotted Moscow 1980, so there's no point there
plt.annotate("US boycotted\nMoscow 1980", xy = (1980, 5), ha = "center", fontsize = 9, color = "gray")

plt.title("Team USA Medals at Every Summer Games Since 1948")
plt.ylabel("Medals")
plt.ylim(0, 190)
plt.show()
```

![](readme_files/figure-commonmark/cell-22-output-1.png)

> MY TAKE: The US is in an interesting spot because it has never really
> had a true home bump. LA 1984 only looks huge because the Soviet Union
> and East Germany boycotted, and Atlanta 1996 gave basically nothing.
> LA 2028 will be the first US Summer Olympics since 1996, and I think
> US sports have come back stronger since the pandemic changed how
> sports and the Olympics worked. Plus, LA’s weather is about as good as
> it gets for competing. Even if the medal count doesn’t jump like
> Spain’s did, home soil still counts for something.

## Is It Just Luck?

Countries’ medal counts bounce around anyway. Would a random country in
a random year jump just as much?

Simulation time (iteration notes: “any simulation is going to require a
for loop”). The jump here is measured as **% of all medals handed out**
at that Games, so countries big and small are on the same scale. I
compare real hosts to 1,000 random country/year picks.

``` python
# Total medals handed out at each Summer Games, merged on to get each country's % of all medals
total_medals = country_medals.groupby("Year")["medals"].sum().reset_index(name = "total")
summer_medals = country_medals[country_medals["Season"] == "Summer"].merge(total_medals, on = "Year")
summer_medals["pct_of_all"] = summer_medals["medals"] / summer_medals["total"] * 100

# Helper function: % of all medals in a given year minus their average
# over the 2 Games before and 2 after
def jump(country, year):
    spot = summer_years.index(year)
    nearby = summer_years[max(0, spot - 2):spot] + summer_years[spot + 1:spot + 3]
    c = summer_medals[summer_medals["region"] == country]
    that_year = c.loc[c["Year"] == year, "pct_of_all"].sum()
    around = np.mean([c.loc[c["Year"] == y, "pct_of_all"].sum() for y in nearby])
    return that_year - around

# The real hosts' jumps
host_jumps = [jump(c, y) for c, y in zip(host_games["host_region"], host_games["Year"])]

# Random non-host picks from 1948 on
pool = summer_medals[summer_medals["Year"] >= 1948].merge(
    host_games[["Year", "host_region"]], on = "Year", how = "left")
pool = pool[pool["region"] != pool["host_region"]].reset_index(drop = True)

np.random.seed(1001)    # same random picks every time I render
n_sims = 1000
random_jumps = [None] * n_sims   # pre-allocating

for s in range(n_sims):
    pick = pool.iloc[np.random.randint(0, len(pool))]
    random_jumps[s] = jump(pick["region"], pick["Year"])

print("Real hosts, average jump:     ", round(np.mean(host_jumps), 2), "% of all medals")
print("Random countries, average jump:", round(np.mean(random_jumps), 2), "% of all medals")
print("Share of random picks that beat the average host:",
      np.mean(np.array(random_jumps) >= np.mean(host_jumps)))
```

    Real hosts, average jump:      2.93 % of all medals
    Random countries, average jump: 0.08 % of all medals
    Share of random picks that beat the average host: 0.018

> MY TAKE: It’s not luck. A random country basically never jumps the way
> a host does (only 1.8% of random picks matched the average host). The
> numbers back up what athletes already feel. These athletes earned it
> and worked for it, and at home they get to compete not just for their
> country, but in front of it.

## Conclusion

> MY TAKE: So, is home-field advantage real at the Olympics? Yes. Since
> 1948, the average Summer host has gone from about 32 medals to about
> 58 when hosting, almost double, and a simulation showed that jump
> isn’t luck. A big part of it is that hosts get automatic spots and
> send much bigger teams, so the bump helps mid-level countries the
> most, like Spain, South Korea, China and the UK. The US is the
> exception. Atlanta 1996 gave no real bump, and LA 1984 is inflated by
> the boycott. For LA 2028, I’d expect home crowds, great conditions and
> maybe a few extra medals, but not the kind of jump smaller countries
> get. One caveat: boycotts (1980 and 1984) mess with some of the
> numbers, and hosts usually invest more money in sports in the years
> before hosting, so not all of the bump comes from competing at home.
