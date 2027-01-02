"""Example 4: Mapping 60 mixed-issue public comments in one forward pass (`stance`, `mode='fast'`).

Scores all 1,770 unordered pairs across 3 unrelated municipal policy debates (transit
upzoning, congestion pricing, and municipal solar/grid investment) in a single pass with
no predefined codebook — separating issues, opposing camps, and bridge voices.
"""

import os
import time
from weave import Weave

MODEL = os.environ.get("WEAVE_MODEL", "eltokh7/weave-8b-v0.2")

comments = [
    {"id": "H01", "text": "Legalizing fourplexes within half a mile of rail stops is the fastest way to cool rents."},
    {"id": "H02", "text": "Every new apartment near transit means fewer families priced out to two-hour exurban commutes."},
    {"id": "H03", "text": "Eliminating single-family zoning around subway stations expands housing choice for working renters."},
    {"id": "H04", "text": "Decades of exclusionary zoning created this shortage; upzoning transit corridors directly fixes supply."},
    {"id": "H05", "text": "Young teachers and nurses cannot live near work unless we allow taller multifamily buildings near stations."},
    {"id": "H06", "text": "Building dense housing next to trains cuts car trips and lowers household rent burdens."},
    {"id": "H07", "text": "Parking minimums and height caps near transit waste public rail investment; lift them now."},
    {"id": "H08", "text": "Cities that upzoned near transit saw rent growth flatten while neighborhoods stayed vibrant."},
    {"id": "H09", "text": "High-density rezoning will overwhelm neighborhood streets, block sunlight, and destroy historic character."},
    {"id": "H10", "text": "Blanket upzoning hands windfall profits to developers while crowding our already full elementary schools."},
    {"id": "H11", "text": "Existing homeowners bought into quiet low-rise blocks and should not have six-story apartments next door."},
    {"id": "H12", "text": "Adding thousands of units without new sewers or parking will create daily gridlock on residential streets."},
    {"id": "H13", "text": "Luxury infill towers raise land values and push out long-time neighbors rather than creating affordable homes."},
    {"id": "H14", "text": "State-mandated upzoning strips local communities of control over their own neighborhood planning."},
    {"id": "H15", "text": "Our street parking is already impossible; removing parking requirements for new apartments is reckless."},
    {"id": "H16", "text": "Rapid demolition of modest single-family homes erases tree canopy and changes the scale of the town."},
    {"id": "H17", "text": "Allow gentle four-story infill near rail stops, paired with dedicated school and sewer upgrade funding."},
    {"id": "H18", "text": "I support moderate transit upzoning if developer impact fees guarantee green space and tenant protections."},
    {"id": "H19", "text": "Target higher density to commercial avenues first while phasing in modest duplexes on side streets."},
    {"id": "H20", "text": "We need more homes near transit, but new buildings should include family-sized units and street trees."},

    {"id": "C01", "text": "Charging a downtown peak toll is the only proven way to clear gridlock and fund reliable subways."},
    {"id": "C02", "text": "Congestion pricing sped up ambulances and buses in London and Stockholm; our core needs the same."},
    {"id": "C03", "text": "Drivers entering the busiest square miles at rush hour impose huge delays on everyone and should pay for it."},
    {"id": "C04", "text": "Dedicated toll revenue finally gives the transit authority stable funding to modernize century-old signals."},
    {"id": "C05", "text": "Cleaner air and quieter downtown streets are worth a modest peak-hour fee on single-occupancy cars."},
    {"id": "C06", "text": "Businesses benefit when delivery trucks stop sitting in hour-long traffic caused by unpriced rush-hour cars."},
    {"id": "C07", "text": "A dynamic rush-hour charge shifts discretionary trips off peak and gets buses moving at real speeds."},
    {"id": "C08", "text": "Pricing scarce downtown road space is basic economics and directly funds better regional rail."},
    {"id": "C09", "text": "Congestion pricing is a regressive tax on outer-borough workers who have no reliable train option."},
    {"id": "C10", "text": "Small restaurants and theaters downtown will lose evening customers if driving into the district costs extra."},
    {"id": "C11", "text": "Fix the dirty, delayed subways first before punishing drivers with another daily toll."},
    {"id": "C12", "text": "Hospital night-shift staff and tradespeople carrying tools cannot take the bus; this fee hurts working families."},
    {"id": "C13", "text": "Drivers already pay gas taxes, bridge tolls, and registration fees — a downtown cordon is double taxation."},
    {"id": "C14", "text": "Traffic will simply divert onto border neighborhoods, dumping extra exhaust onto residential side streets."},
    {"id": "C15", "text": "Small contractors will pass the congestion charge straight onto city residents through higher repair bills."},
    {"id": "C16", "text": "The transit agency wastes billions on bloated capital projects; handing it another toll will not fix service."},
    {"id": "C17", "text": "Implement peak-only congestion pricing with full exemptions for low-income commuters and night-shift workers."},
    {"id": "C18", "text": "Start with a lower pilot toll and tie every dollar to audited bus-lane and subway reliability milestones."},
    {"id": "C19", "text": "Toll peak single-occupancy vehicles while capping daily charges for commercial vans and emergency trades."},
    {"id": "C20", "text": "Congestion fees make sense if outer-ring express bus routes expand six months before tolling begins."},

    {"id": "E01", "text": "Putting solar panels and batteries on every public school roof cuts city power bills and keeps shelters lit during storms."},
    {"id": "E02", "text": "A municipal microgrid bond pays for itself through lower peak electricity charges and federal clean-energy credits."},
    {"id": "E03", "text": "Local battery storage shields residents from summer heatwave blackouts when regional transmission lines strain."},
    {"id": "E04", "text": "Public rooftop solar creates local union electrical jobs while cutting municipal carbon emissions immediately."},
    {"id": "E05", "text": "Owning city clean generation locks in predictable power costs for twenty years instead of volatile fossil fuel spikes."},
    {"id": "E06", "text": "Cooling centers backed by solar microgrids save lives during extreme summer outages."},
    {"id": "E07", "text": "Municipal buildings have acres of flat sunny roofs sitting idle; turning them into power plants is a no-brainer."},
    {"id": "E08", "text": "Distributed city batteries shave expensive afternoon peak demand and stabilize the local distribution feeder."},
    {"id": "E09", "text": "Issuing a half-billion-dollar energy bond raises property taxes for technologies the city has no expertise running."},
    {"id": "E10", "text": "Municipalities routinely botch complex utility builds; leave grid generation to regulated power providers."},
    {"id": "E11", "text": "Cloudy winter weeks mean rooftop solar cannot replace firm dispatchable power, yet taxpayers shoulder the debt."},
    {"id": "E12", "text": "Maintenance and battery replacement costs in ten years are hidden in rosy city spreadsheets."},
    {"id": "E13", "text": "City Hall should fix potholes and water mains before borrowing hundreds of millions to play electric utility."},
    {"id": "E14", "text": "Large lithium battery installations next to neighborhood schools raise real fire-safety concerns."},
    {"id": "E15", "text": "Procurement delays and prevailing-wage rules will make city-built solar twice as expensive as private bids."},
    {"id": "E16", "text": "Higher municipal debt service squeezes library and park budgets for the next two decades."},
    {"id": "E17", "text": "Start with solar-plus-storage strictly on emergency shelters and hospitals before expanding to every city roof."},
    {"id": "E18", "text": "Use competitive third-party power-purchase leases on municipal roofs so private firms take maintenance risk."},
    {"id": "E19", "text": "Pilot battery backup at three firehouses with transparent quarterly cost audits before issuing a larger bond."},
    {"id": "E20", "text": "Support school rooftop solar only if third-party safety siting rules keep large batteries away from classrooms."},
]


def run(w: Weave) -> None:
    n = len(comments)
    n_pairs = n * (n - 1) // 2
    t0 = time.perf_counter()
    res = w.stance(
        comments,
        on="text",
        id="id",
        criterion="Comment A supports or opposes the policy position of Comment B on the same issue",
        mode="fast",
    )
    dt = time.perf_counter() - t0
    print(res)
    print(f"Scored {n_pairs:,} pairs in {dt:.2f}s ({n_pairs / max(dt, 1e-6):,.0f} pairs/s)")
    print(f"Detected {len(res.camps)} camps | {len(res.bridges)} bridge voices")
    for idx, camp in enumerate(res.camps[:4]):
        print(f"  camp {idx} ({len(camp)} comments): {camp[:8]}{'...' if len(camp) > 8 else ''}")
    if res.bridges:
        print("Top bridges:", [(b["id"], round(b["bridge_score"], 3)) for b in res.bridges[:5]])


if __name__ == "__main__":
    run(Weave.from_pretrained(MODEL))
