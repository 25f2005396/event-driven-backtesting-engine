# Assumptions and limitations

## Timing

- Data is daily. All symbols with a bar on the same date are processed together.
- A strategy sees bars up to and including the current close. Its orders can fill from the
  next bar on which the symbol trades.
- A symbol with no bar on a date does not trade that day and keeps its last price. If its data
  ends early, for example after a delisting, an open position stays at that price.
- Positions still open at the end are valued at the last close and are not closed.

## Orders

- **Market orders** fill at the open, moved against the trader by the slippage rate.
- **Limit orders** fill at the open if it is already at or beyond the limit, with slippage that
  cannot pass the limit. Otherwise they fill at the limit if the day's range reaches it. They
  expire after `limit_ttl_bars` bars, or when a newer signal asks for a different position.
- With limit orders selected, exits are limit orders too, so a position may stay open after an
  exit signal until a limit is reached.
- Daily bars do not show the path within the day, so limit fills are approximate. A real order
  might not fill when a price is only touched.
- When several orders can fill on one bar, those at the open go first. Within each group,
  orders that reduce a position go before those that increase one.

## Sizing

- Each symbol receives an equal share of `allocation` × equity when a position opens. The
  position is not rebalanced afterwards.
- The share is based on every symbol in the run, including any whose data starts later.
- Quantities are whole shares.

## Costs

- Commission is a rate on traded value with an optional minimum per order. Tax rates for
  purchases and sales are set separately.
- Borrow fees use a constant annual rate, the previous close and calendar days ÷ 365.
- Cash earns no interest.

## Short selling

Short selling follows a simplified, fully collateralised model, which does not represent
actual brokerage margin requirements.

- When a position is opened or increased, the total absolute value of all positions must not
  exceed equity after the costs of the trade. This is checked when the order is created and
  again when it fills, using opening prices for other holdings. Slippage counts as a cost.
- An order over the limit is reduced, or rejected if nothing fits. The part of an order that
  closes a position is always allowed.
- If prices move an existing position above the limit, new exposure is blocked, but there is no
  margin call.
- Shares are assumed to be available to borrow.
- The run stops if equity is zero or below at a close. A price gap can make it negative.

## Performance measures

- All measures are after costs. Volatility and the Sharpe ratio use daily returns, the sample
  standard deviation and 252 periods a year. CAGR uses calendar time.
- A closed trade is any quantity closed by one fill, so a partial closure counts separately.
  Its costs include a share of entry costs and borrow fees.
- Undefined measures, such as a win rate with no trades, are reported as missing.

## Not modelled

Market impact, partial fills due to volume, changes in share availability, dividends and
corporate actions, and currency conversion. The look-ahead checks do not detect survivorship
bias or parameters chosen after viewing the full dataset.
