# Experiment 8 Case Studies

## SANITY_001 - FEVER

- Claim: Tyrion Lannister is also referred to another name.
- Expected decision: `defer`
- Evidence: FEVER label is NOT ENOUGH INFO; the dataset supplies no gold evidence sentence for this claim.

## SANITY_002 - FEVER

- Claim: Roger Moore was born in October.
- Expected decision: `accept`
- Evidence: FEVER gold evidence references: Roger Moore sentence 0

## SANITY_003 - FEVER

- Claim: A strait separates Qatar from Bahrain.
- Expected decision: `accept`
- Evidence: FEVER gold evidence references: Qatar sentence 2 | Qatar sentence 2 | Qatar sentence 2

## SANITY_004 - FEVER

- Claim: Morgan Freeman did not win an Academy Award in 2005.
- Expected decision: `reject`
- Evidence: FEVER gold evidence references: Morgan Freeman sentence 1

## SANITY_005 - FEVER

- Claim: The Philippines's economy has been and always be the same.
- Expected decision: `reject`
- Evidence: FEVER gold evidence references: Philippines sentence 32

## SANITY_006 - FEVER

- Claim: Ministates exclude Liechtenstein.
- Expected decision: `reject`
- Evidence: FEVER gold evidence references: Ministate sentence 3

## SANITY_007 - FEVER

- Claim: Marlon Brando played a role.
- Expected decision: `accept`
- Evidence: FEVER gold evidence references: Marlon Brando sentence 8

## SANITY_008 - FEVER

- Claim: The first single by The Who reached the UK top ten.
- Expected decision: `defer`
- Evidence: FEVER label is NOT ENOUGH INFO; the dataset supplies no gold evidence sentence for this claim.
