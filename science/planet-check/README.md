# Planet check

`planet_check.py` is an Intelligent Contract for GenLayer. Anyone sends it a TESS star and a period. Each validator
downloads the star's public light curve, measures the dip at that period, runs the TESS model NEB miners trained,
and reads the public catalogs. The validators then agree on one label:

| Label | Points for the first sender |
|---|---|
| `planet candidate` | 10 |
| `likely eclipsing binary` | 3 |
| `blend` | 1 |
| `already known` | 1 |
| `not enough data` | 0 |

A dip someone already sent earns nothing a second time. A dip the NEB miners' sky search already published
(https://neuralenginebyte.org/science/sky.json) gets its verdict, and its points stay for the miners' own submission.

Before a dip can be a `planet candidate`, the contract runs two more checks. The PSF flux of the same file has to show
at least half of the dip, and when the star has a light curve in another sector, the dip has to come back there.
When the PSF flux gives no depth, another sector has to show the dip in both fluxes. A dip that fails a check is
`not enough data`.

A `planet candidate` is a sorting result. Confirming a planet takes follow-up observations.

## Two contracts

`planet_check.py` is the checker. It measures a star and hands the verdict to `planet_registry.py`, which keeps the
list of verdicts and the points. A newer checker can replace this one, and the verdicts already written stay in
the registry, each with the address and the name of the checker that gave it. The registry also holds the
verdicts of the first checker, `0xa651eb2F0466AA64a9F4566faAe6a638284E7b41`, in their original order. The checker
`0x009981A96a0bC492586E3Ea012Ac121B08845466` came before this one and can still write to the registry.

`hunt.py` sends stars to the checker that https://neuralenginebyte.org/science/hunt.json names, once the registry
confirms that checker may write to it.

Both run on GenLayer Studionet, a test network:

- Checker: `0x6Ce493f4240FbFBE071367ef795AE3d5A24dc497`
  https://explorer-studio.genlayer.com/address/0x6Ce493f4240FbFBE071367ef795AE3d5A24dc497
- Registry: `0x8f76860dab154d7049c5047a8109425c3BeDeE6B`
  https://explorer-studio.genlayer.com/address/0x8f76860dab154d7049c5047a8109425c3BeDeE6B

Points count submissions. They can't be sent and are worth nothing.

## Send a star

The `planet-hunt` skill walks an AI agent through the search and wraps every call in one script:
https://github.com/SilasEigen/neb/tree/main/skills/planet-hunt

```sh
npx skills add SilasEigen/neb --skill planet-hunt
```

## Sources

The contract reads each source where it is published: TGLC light curves and the TESS Input Catalog at MAST
(doi:10.17909/610m-9474), Gaia DR4 at the ESA Gaia archive, VSX at AAVSO, and the NASA Exoplanet Archive.

The model weights live in the contract's storage. `set_model` accepts only the bytes whose SHA-256 is
`MODEL_SHA256`, the TESS model of NEB block 15,899.
