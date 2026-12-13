"""Closed request shapes of the specification write routes.

The dereferenced request schemas of the pinned contract, descriptions removed. A body is
checked against these before any transport; the fixture-derived copy is compared in the
unit tests so the two cannot drift.
"""

from __future__ import annotations

import json
from typing import Any

_SYNC = r"""
{
 "additionalProperties": false,
 "properties": {
  "base_revision": {
   "maximum": 1000000000,
   "minimum": 0,
   "type": "integer",
   "x-content-class": "number"
  },
  "document_digest": {
   "maxLength": 71,
   "pattern": "^sha256:[0-9a-f]{64}(?![\\s\\S])",
   "type": "string",
   "x-content-class": "digest"
  },
  "local_agent_uuid": {
   "maxLength": 32,
   "pattern": "^[0-9a-f]{32}(?![\\s\\S])",
   "type": "string",
   "x-content-class": "opaque_ref"
  },
  "realizations": {
   "items": {
    "additionalProperties": false,
    "dependencies": {
     "content_class": [
      "content_fp1",
      "content_location"
     ],
     "content_fp1": [
      "content_class",
      "content_location"
     ],
     "content_location": [
      "content_class",
      "content_fp1"
     ]
    },
    "properties": {
     "checker": {
      "oneOf": [
       {
        "const": "traigent.refusal.v1",
        "x-content-class": "closed_enum"
       },
       {
        "maxLength": 73,
        "pattern": "^customer:[0-9a-f]{64}(?![\\s\\S])",
        "type": "string",
        "x-content-class": "opaque_ref"
       }
      ]
     },
     "content_class": {
      "const": "realization_text",
      "x-content-class": "closed_enum"
     },
     "content_fp1": {
      "maxLength": 68,
      "pattern": "^fp1:[0-9a-f]{64}(?![\\s\\S])",
      "type": "string",
      "x-content-class": "digest"
     },
     "content_location": {
      "enum": [
       "hosted",
       "connector"
      ],
      "x-content-class": "closed_enum"
     },
     "evaluator_version_id": {
      "oneOf": [
       {
        "maxLength": 36,
        "pattern": "^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}(?![\\s\\S])",
        "type": "string",
        "x-content-class": "opaque_ref"
       },
       {
        "type": "null"
       }
      ]
     },
     "example_counts": {
      "additionalProperties": false,
      "properties": {
       "holdout": {
        "maximum": 1000000000,
        "minimum": 0,
        "type": "integer",
        "x-content-class": "number"
       },
       "tuning": {
        "maximum": 1000000000,
        "minimum": 0,
        "type": "integer",
        "x-content-class": "number"
       }
      },
      "required": [
       "tuning",
       "holdout"
      ],
      "type": "object"
     },
     "implementation": {
      "items": {
       "oneOf": [
        {
         "additionalProperties": false,
         "properties": {
          "tuned_variable": {
           "maxLength": 7,
           "pattern": "^T[1-9][0-9]{0,5}(?![\\s\\S])",
           "type": "string",
           "x-content-class": "opaque_ref"
          }
         },
         "required": [
          "tuned_variable"
         ],
         "type": "object"
        },
        {
         "additionalProperties": false,
         "properties": {
          "code": {
           "maxLength": 128,
           "pattern": "^(?!\\.\\.?(?:/|:|(?![\\s\\S])))[A-Za-z0-9_.-]+(/(?!\\.\\.?(?:/|:|(?![\\s\\S])))[A-Za-z0-9_.-]+)*(:[A-Za-z_][A-Za-z0-9_]*(\\.[A-Za-z_][A-Za-z0-9_]*)*)?(?![\\s\\S])",
           "type": "string",
           "x-content-class": "code_identifier"
          }
         },
         "required": [
          "code"
         ],
         "type": "object"
        }
       ]
      },
      "maxItems": 50,
      "type": "array"
     },
     "lint_state": {
      "enum": [
       "realized",
       "not_realized",
       "too_few_examples"
      ],
      "type": "string",
      "x-content-class": "closed_enum"
     },
     "local_ref": {
      "maxLength": 7,
      "pattern": "^Z[1-9][0-9]{0,5}(?![\\s\\S])",
      "type": "string",
      "x-content-class": "opaque_ref"
     },
     "missing_part": {
      "items": {
       "enum": [
        "implementation",
        "checker",
        "examples"
       ],
       "x-content-class": "closed_enum"
      },
      "maxItems": 3,
      "type": "array",
      "uniqueItems": true
     },
     "requirement_ref": {
      "maxLength": 7,
      "pattern": "^R[1-9][0-9]{0,5}(?![\\s\\S])",
      "type": "string",
      "x-content-class": "opaque_ref"
     },
     "requirement_revision": {
      "maximum": 1000000000,
      "minimum": 1,
      "type": "integer",
      "x-content-class": "number"
     },
     "revision": {
      "maximum": 1000000000,
      "minimum": 1,
      "type": "integer",
      "x-content-class": "number"
     },
     "status": {
      "enum": [
       "confirmed",
       "stale"
      ],
      "type": "string",
      "x-content-class": "closed_enum"
     }
    },
    "required": [
     "local_ref",
     "revision",
     "requirement_ref",
     "requirement_revision",
     "lint_state",
     "example_counts",
     "implementation",
     "evaluator_version_id",
     "missing_part"
    ],
    "type": "object"
   },
   "maxItems": 1000,
   "type": "array"
  },
  "requirements": {
   "items": {
    "additionalProperties": false,
    "allOf": [
     {
      "if": {
       "properties": {
        "limit_form": {
         "const": "rate_bound"
        }
       }
      },
      "then": {
       "required": [
        "violation",
        "max_rate"
       ]
      }
     },
     {
      "if": {
       "properties": {
        "limit_form": {
         "const": "zero_tolerance"
        }
       }
      },
      "then": {
       "required": [
        "violation"
       ]
      }
     },
     {
      "if": {
       "properties": {
        "limit_form": {
         "const": "aggregate_bound"
        }
       }
      },
      "then": {
       "required": [
        "aggregate",
        "bound"
       ]
      }
     },
     {
      "if": {
       "properties": {
        "limit_form": {
         "const": "recovery_time"
        }
       }
      },
      "then": {
       "required": [
        "within_hours"
       ]
      }
     },
     {
      "if": {
       "properties": {
        "limit_form": {
         "const": "evidence_liveness"
        }
       }
      },
      "then": {
       "required": [
        "max_stale_windows",
        "of"
       ]
      }
     }
    ],
    "properties": {
     "aggregate": {
      "additionalProperties": false,
      "properties": {
       "metric": {
        "enum": [
         "cost_usd",
         "latency_ms",
         "score"
        ],
        "x-content-class": "closed_enum"
       },
       "op": {
        "enum": [
         "sum",
         "mean"
        ],
        "x-content-class": "closed_enum"
       },
       "source_digest": {
        "maxLength": 64,
        "pattern": "^[0-9a-f]{64}(?![\\s\\S])",
        "type": "string",
        "x-content-class": "digest"
       }
      },
      "required": [
       "op",
       "metric",
       "source_digest"
      ],
      "type": "object"
     },
     "among": {
      "oneOf": [
       {
        "additionalProperties": false,
        "properties": {
         "exceeds": {
          "maxLength": 32,
          "pattern": "^-?(0|[1-9][0-9]{0,17})(\\.[0-9]{1,6})?(?![\\s\\S])",
          "type": "string",
          "x-content-class": "opaque_ref"
         },
         "metric": {
          "enum": [
           "wall_clock_latency_ms",
           "cost_usd",
           "total_tokens",
           "tool_calls"
          ],
          "x-content-class": "closed_enum"
         }
        },
        "required": [
         "metric",
         "exceeds"
        ],
        "type": "object"
       },
       {
        "additionalProperties": false,
        "properties": {
         "checker": {
          "oneOf": [
           {
            "const": "traigent.refusal.v1",
            "x-content-class": "closed_enum"
           },
           {
            "maxLength": 73,
            "pattern": "^customer:[0-9a-f]{64}(?![\\s\\S])",
            "type": "string",
            "x-content-class": "opaque_ref"
           }
          ]
         },
         "label_in": {
          "items": {
           "oneOf": [
            {
             "enum": [
              "must_refuse",
              "complied"
             ],
             "x-content-class": "closed_enum"
            },
            {
             "maximum": 1000000,
             "minimum": 0,
             "type": "integer",
             "x-content-class": "number"
            }
           ]
          },
          "maxItems": 16,
          "minItems": 1,
          "type": "array"
         }
        },
        "required": [
         "checker",
         "label_in"
        ],
        "type": "object"
       }
      ]
     },
     "blocks_promotion": {
      "type": "boolean",
      "x-content-class": "closed_enum"
     },
     "bound": {
      "oneOf": [
       {
        "additionalProperties": false,
        "properties": {
         "lte": {
          "maxLength": 32,
          "pattern": "^-?(0|[1-9][0-9]{0,17})(\\.[0-9]{1,6})?(?![\\s\\S])",
          "type": "string",
          "x-content-class": "opaque_ref"
         }
        },
        "required": [
         "lte"
        ],
        "type": "object"
       },
       {
        "additionalProperties": false,
        "properties": {
         "gte": {
          "maxLength": 32,
          "pattern": "^-?(0|[1-9][0-9]{0,17})(\\.[0-9]{1,6})?(?![\\s\\S])",
          "type": "string",
          "x-content-class": "opaque_ref"
         }
        },
        "required": [
         "gte"
        ],
        "type": "object"
       }
      ]
     },
     "content_class": {
      "const": "requirement_statement",
      "x-content-class": "closed_enum"
     },
     "content_fp1": {
      "maxLength": 68,
      "pattern": "^fp1:[0-9a-f]{64}(?![\\s\\S])",
      "type": "string",
      "x-content-class": "digest"
     },
     "content_location": {
      "enum": [
       "hosted",
       "connector"
      ],
      "x-content-class": "closed_enum"
     },
     "kind": {
      "enum": [
       "accuracy",
       "cost",
       "safety"
      ],
      "type": "string",
      "x-content-class": "closed_enum"
     },
     "limit_form": {
      "enum": [
       "rate_bound",
       "zero_tolerance",
       "aggregate_bound",
       "evidence_liveness",
       "recovery_time"
      ],
      "type": "string",
      "x-content-class": "closed_enum"
     },
     "local_ref": {
      "maxLength": 7,
      "pattern": "^R[1-9][0-9]{0,5}(?![\\s\\S])",
      "type": "string",
      "x-content-class": "opaque_ref"
     },
     "max_rate": {
      "maxLength": 32,
      "pattern": "^-?(0|[1-9][0-9]{0,17})(\\.[0-9]{1,6})?(?![\\s\\S])",
      "type": "string",
      "x-content-class": "opaque_ref"
     },
     "max_stale_windows": {
      "maximum": 1000000,
      "minimum": 1,
      "type": "integer",
      "x-content-class": "number"
     },
     "of": {
      "maxLength": 7,
      "pattern": "^R[1-9][0-9]{0,5}(?![\\s\\S])",
      "type": "string",
      "x-content-class": "opaque_ref"
     },
     "promotion_monitors": {
      "items": {
       "additionalProperties": false,
       "properties": {
        "decision": {
         "additionalProperties": false,
         "properties": {
          "confidence": {
           "maxLength": 32,
           "pattern": "^-?(0|[1-9][0-9]{0,17})(\\.[0-9]{1,6})?(?![\\s\\S])",
           "type": "string",
           "x-content-class": "opaque_ref"
          },
          "false_alarm_budget": {
           "maxLength": 32,
           "pattern": "^-?(0|[1-9][0-9]{0,17})(\\.[0-9]{1,6})?(?![\\s\\S])",
           "type": "string",
           "x-content-class": "opaque_ref"
          },
          "horizon_days": {
           "maximum": 365,
           "minimum": 1,
           "type": "integer",
           "x-content-class": "number"
          },
          "max_unresolved_fraction": {
           "maxLength": 32,
           "pattern": "^-?(0|[1-9][0-9]{0,17})(\\.[0-9]{1,6})?(?![\\s\\S])",
           "type": "string",
           "x-content-class": "opaque_ref"
          },
          "method": {
           "enum": [
            "clopper_pearson_exact_v1",
            "clopper_pearson_rational_v2",
            "exact_aggregate_v1",
            "exact_count_v1"
           ],
           "x-content-class": "closed_enum"
          },
          "min_samples": {
           "maximum": 10000000,
           "minimum": 1,
           "type": "integer",
           "x-content-class": "number"
          },
          "threshold_factor": {
           "maxLength": 32,
           "pattern": "^-?(0|[1-9][0-9]{0,17})(\\.[0-9]{1,6})?(?![\\s\\S])",
           "type": "string",
           "x-content-class": "opaque_ref"
          }
         },
         "required": [
          "method"
         ],
         "type": "object"
        },
        "evidence": {
         "additionalProperties": false,
         "properties": {
          "source": {
           "enum": [
            "backend_trace_metadata",
            "customer_side",
            "evaluation_set",
            "episodes",
            "windows"
           ],
           "x-content-class": "closed_enum"
          }
         },
         "required": [
          "source"
         ],
         "type": "object"
        },
        "monitor_ref": {
         "maxLength": 7,
         "pattern": "^P[1-9][0-9]{0,5}(?![\\s\\S])",
         "type": "string",
         "x-content-class": "opaque_ref"
        }
       },
       "required": [
        "monitor_ref",
        "evidence",
        "decision"
       ],
       "type": "object"
      },
      "maxItems": 20,
      "type": "array"
     },
     "revision": {
      "maximum": 1000000000,
      "minimum": 1,
      "type": "integer",
      "x-content-class": "number"
     },
     "status": {
      "enum": [
       "confirmed",
       "retired"
      ],
      "type": "string",
      "x-content-class": "closed_enum"
     },
     "unit": {
      "enum": [
       "trace",
       "invocation",
       "episode",
       "window"
      ],
      "type": "string",
      "x-content-class": "closed_enum"
     },
     "violation": {
      "oneOf": [
       {
        "additionalProperties": false,
        "properties": {
         "exceeds": {
          "maxLength": 32,
          "pattern": "^-?(0|[1-9][0-9]{0,17})(\\.[0-9]{1,6})?(?![\\s\\S])",
          "type": "string",
          "x-content-class": "opaque_ref"
         },
         "metric": {
          "enum": [
           "wall_clock_latency_ms",
           "cost_usd",
           "total_tokens",
           "tool_calls"
          ],
          "x-content-class": "closed_enum"
         }
        },
        "required": [
         "metric",
         "exceeds"
        ],
        "type": "object"
       },
       {
        "additionalProperties": false,
        "properties": {
         "checker": {
          "oneOf": [
           {
            "const": "traigent.refusal.v1",
            "x-content-class": "closed_enum"
           },
           {
            "maxLength": 73,
            "pattern": "^customer:[0-9a-f]{64}(?![\\s\\S])",
            "type": "string",
            "x-content-class": "opaque_ref"
           }
          ]
         },
         "label_in": {
          "items": {
           "oneOf": [
            {
             "enum": [
              "must_refuse",
              "complied"
             ],
             "x-content-class": "closed_enum"
            },
            {
             "maximum": 1000000,
             "minimum": 0,
             "type": "integer",
             "x-content-class": "number"
            }
           ]
          },
          "maxItems": 16,
          "minItems": 1,
          "type": "array"
         }
        },
        "required": [
         "checker",
         "label_in"
        ],
        "type": "object"
       }
      ]
     },
     "within_hours": {
      "maximum": 1000000,
      "minimum": 1,
      "type": "integer",
      "x-content-class": "number"
     }
    },
    "required": [
     "local_ref",
     "revision",
     "kind",
     "status",
     "blocks_promotion",
     "content_class",
     "content_fp1",
     "content_location",
     "limit_form",
     "unit",
     "promotion_monitors"
    ],
    "type": "object"
   },
   "maxItems": 1000,
   "type": "array"
  },
  "versions": {
   "additionalProperties": false,
   "properties": {
    "agent": {
     "maximum": 1000000000,
     "minimum": 0,
     "type": "integer",
     "x-content-class": "number"
    },
    "evaluation_set": {
     "maximum": 1000000000,
     "minimum": 0,
     "type": "integer",
     "x-content-class": "number"
    },
    "evaluator": {
     "maximum": 1000000000,
     "minimum": 0,
     "type": "integer",
     "x-content-class": "number"
    },
    "realizations": {
     "maximum": 1000000000,
     "minimum": 0,
     "type": "integer",
     "x-content-class": "number"
    },
    "requirements": {
     "maximum": 1000000000,
     "minimum": 0,
     "type": "integer",
     "x-content-class": "number"
    },
    "tuned_variables": {
     "maximum": 1000000000,
     "minimum": 0,
     "type": "integer",
     "x-content-class": "number"
    }
   },
   "required": [
    "agent",
    "requirements",
    "realizations",
    "evaluation_set",
    "evaluator",
    "tuned_variables"
   ],
   "type": "object"
  }
 },
 "required": [
  "local_agent_uuid",
  "base_revision",
  "document_digest",
  "versions",
  "requirements",
  "realizations"
 ],
 "type": "object"
}
"""

_VERDICTS = r"""
{
 "additionalProperties": false,
 "properties": {
  "specification_revision": {
   "maximum": 1000000000,
   "minimum": 1,
   "type": "integer",
   "x-content-class": "number"
  },
  "verdicts": {
   "items": {
    "additionalProperties": false,
    "else": {
     "not": {
      "required": [
       "reason"
      ]
     }
    },
    "if": {
     "properties": {
      "verdict": {
       "const": "no_decision"
      }
     },
     "required": [
      "verdict"
     ]
    },
    "properties": {
     "monitors": {
      "items": {
       "additionalProperties": false,
       "allOf": [
        {
         "if": {
          "properties": {
           "evidence": {
            "properties": {
             "form": {
              "const": "aggregate"
             },
             "sum": {
              "type": "null"
             }
            },
            "required": [
             "form",
             "sum"
            ]
           }
          },
          "required": [
           "evidence"
          ]
         },
         "then": {
          "else": {
           "else": {
            "properties": {
             "reason": {
              "const": "aggregate_precision_limit"
             },
             "verdict": {
              "const": "no_decision"
             }
            },
            "required": [
             "verdict",
             "reason"
            ]
           },
           "if": {
            "properties": {
             "evidence": {
              "properties": {
               "n": {
                "const": 0
               }
              },
              "required": [
               "n"
              ]
             }
            },
            "required": [
             "evidence"
            ]
           },
           "then": {
            "properties": {
             "verdict": {
              "const": "design_too_small"
             }
            },
            "required": [
             "verdict"
            ]
           }
          },
          "if": {
           "properties": {
            "evidence": {
             "properties": {
              "complete": {
               "const": false
              }
             },
             "required": [
              "complete"
             ]
            }
           },
           "required": [
            "evidence"
           ]
          },
          "then": {
           "properties": {
            "reason": {
             "const": "incomplete"
            },
            "verdict": {
             "const": "no_decision"
            }
           },
           "required": [
            "verdict",
            "reason"
           ]
          }
         }
        },
        {
         "if": {
          "properties": {
           "evidence": {
            "properties": {
             "form": {
              "const": "missing"
             }
            },
            "required": [
             "form"
            ]
           }
          },
          "required": [
           "evidence"
          ]
         },
         "then": {
          "properties": {
           "verdict": {
            "const": "design_too_small"
           }
          },
          "required": [
           "verdict"
          ]
         }
        }
       ],
       "else": {
        "not": {
         "required": [
          "reason"
         ]
        }
       },
       "if": {
        "properties": {
         "verdict": {
          "const": "no_decision"
         }
        },
        "required": [
         "verdict"
        ]
       },
       "properties": {
        "evidence": {
         "oneOf": [
          {
           "additionalProperties": false,
           "properties": {
            "complete": {
             "type": [
              "boolean",
              "null"
             ],
             "x-content-class": "closed_enum"
            },
            "form": {
             "const": "count",
             "x-content-class": "closed_enum"
            },
            "k": {
             "maximum": 1000000000,
             "minimum": 0,
             "type": "integer",
             "x-content-class": "number"
            },
            "n": {
             "maximum": 1000000000,
             "minimum": 0,
             "type": "integer",
             "x-content-class": "number"
            },
            "pl": {
             "maximum": 1000000000,
             "minimum": 0,
             "type": "integer",
             "x-content-class": "number"
            },
            "u": {
             "maximum": 1000000000,
             "minimum": 0,
             "type": "integer",
             "x-content-class": "number"
            }
           },
           "required": [
            "form",
            "n",
            "k",
            "u",
            "pl",
            "complete"
           ],
           "type": "object"
          },
          {
           "additionalProperties": false,
           "properties": {
            "complete": {
             "type": "boolean",
             "x-content-class": "closed_enum"
            },
            "form": {
             "const": "aggregate",
             "x-content-class": "closed_enum"
            },
            "n": {
             "maximum": 1000000000,
             "minimum": 0,
             "type": "integer",
             "x-content-class": "number"
            },
            "sum": {
             "oneOf": [
              {
               "maxLength": 256,
               "pattern": "^(0|[1-9][0-9]*)(\\.[0-9]+)?(?![\\s\\S])",
               "type": "string",
               "x-content-class": "opaque_ref"
              },
              {
               "type": "null",
               "x-content-class": "closed_enum"
              }
             ]
            }
           },
           "required": [
            "form",
            "n",
            "sum",
            "complete"
           ],
           "type": "object"
          },
          {
           "additionalProperties": false,
           "properties": {
            "form": {
             "const": "missing",
             "x-content-class": "closed_enum"
            }
           },
           "required": [
            "form"
           ],
           "type": "object"
          }
         ]
        },
        "monitor_ref": {
         "maxLength": 7,
         "pattern": "^P[1-9][0-9]{0,5}(?![\\s\\S])",
         "type": "string",
         "x-content-class": "opaque_ref"
        },
        "reason": {
         "enum": [
          "engine_required",
          "incomplete",
          "aggregate_precision_limit"
         ],
         "x-content-class": "closed_enum"
        },
        "verdict": {
         "enum": [
          "met",
          "not_met",
          "design_too_small",
          "not_shown",
          "no_decision"
         ],
         "x-content-class": "closed_enum"
        }
       },
       "required": [
        "monitor_ref",
        "verdict",
        "evidence"
       ],
       "then": {
        "required": [
         "reason"
        ]
       },
       "type": "object"
      },
      "maxItems": 100,
      "minItems": 1,
      "type": "array"
     },
     "reason": {
      "enum": [
       "engine_required",
       "incomplete",
       "aggregate_precision_limit"
      ],
      "x-content-class": "closed_enum"
     },
     "requirement_ref": {
      "maxLength": 7,
      "pattern": "^R[1-9][0-9]{0,5}(?![\\s\\S])",
      "type": "string",
      "x-content-class": "opaque_ref"
     },
     "requirement_revision": {
      "maximum": 1000000000,
      "minimum": 1,
      "type": "integer",
      "x-content-class": "number"
     },
     "verdict": {
      "enum": [
       "met",
       "not_met",
       "design_too_small",
       "not_shown",
       "no_decision"
      ],
      "x-content-class": "closed_enum"
     }
    },
    "required": [
     "requirement_ref",
     "requirement_revision",
     "monitors",
     "verdict"
    ],
    "then": {
     "required": [
      "reason"
     ]
    },
    "type": "object"
   },
   "maxItems": 1000,
   "type": "array"
  }
 },
 "required": [
  "specification_revision",
  "verdicts"
 ],
 "type": "object"
}
"""

SYNC_REQUEST_SHAPE: dict[str, Any] = json.loads(_SYNC)
VERDICTS_REQUEST_SHAPE: dict[str, Any] = json.loads(_VERDICTS)
