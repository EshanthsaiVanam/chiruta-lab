# LinkedIn post (draft)

Most backtests lie. Mine did too.

Not on purpose. A signal quietly read a price it couldn't have known yet. I
tweaked a parameter "just once more". I looked at the out-of-sample data, didn't
like it, and changed the rules. I assumed trading was nearly free. Every one of
those makes a strategy look better than it is, and none of them shows up as an
error.

So I built a tool to stop my own research from lying to me, and I've open-sourced it.

Chiruta is a research workflow for Claude Code. Before any data is touched, it
interviews you until every rule is exact and writes down how the idea will be
judged. Then it freezes that plan. Underneath sits a hash-pinned backtest engine,
a battery of bias checks, and tests that plant a fake edge, a fake cheat and a
placebo to prove each check can actually fail. The held-back data can be looked
at once. A second look is refused unless you write down why.

It is not a strategy and it makes no performance claims. The demo runs on
synthetic data and correctly concludes "nothing here".

If you test trading ideas, I'd value your feedback:
https://github.com/EshanthsaiVanam/chiruta-lab
