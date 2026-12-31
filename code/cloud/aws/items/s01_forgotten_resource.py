# Pay-per-use arithmetic. The hourly price is a PLACEHOLDER you replace
# with a price you look up; it is not an AWS price.
hourly_price_usd = 0.10                 # placeholder price per hour
hours_per_month = 24 * 365 / 12         # average hours in one month

print(f"hours in an average month: {hours_per_month:.0f}")
for months in (1, 6, 12):
    cost = hourly_price_usd * hours_per_month * months
    print(f"left running for {months:>2} month(s): ${cost:,.2f}")

# Ten copies started by a loop you forgot to stop:
print(f"ten copies for one month: ${10 * hourly_price_usd * hours_per_month:,.2f}")
