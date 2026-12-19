# Part E - Responsible AI Privacy Audit

## Dataset classification

             file              column privacy_classification                                                                                               privacy_decision
       orders.csv            order_id       Quasi-identifier                                                      Pseudonymise; restrict access; needed for order tracking.
       orders.csv         customer_id       Quasi-identifier                                                  Pseudonymise; restrict access; linkable to customer activity.
       orders.csv       restaurant_id       Quasi-identifier                                                               Use internal IDs; restrict partner-level access.
       orders.csv            order_ts       Quasi-identifier                                                Retain only required precision; timestamps can reveal routines.
       orders.csv                city       Quasi-identifier                                          Use for aggregate analysis; avoid combining with detailed timestamps.
       orders.csv               items        Non-identifying                                                                              Retain for operational modelling.
       orders.csv     order_value_inr       Quasi-identifier                                         Restrict access; avoid linking exact values to identifiable customers.
       orders.csv         distance_km       Quasi-identifier                                                 Use for modelling; avoid combining with precise location data.
       orders.csv       prep_time_min        Non-identifying                                                                               Retain for operational analysis.
       orders.csv          rider_load        Non-identifying                                                                               Retain for operational analysis.
       orders.csv             weather        Non-identifying                                                                                          Retain for modelling.
       orders.csv        payment_mode       Quasi-identifier                                                    Retain category only; never store card or bank credentials.
       orders.csv          promo_used        Non-identifying                                                                                    Retain as a binary feature.
       orders.csv   delivery_time_min        Non-identifying                                                                                       Retain for ETA analysis.
       orders.csv           cancelled        Non-identifying                                                                             Retain for cancellation modelling.
       orders.csv       refund_issued        Non-identifying                                                                          Restrict access to operational teams.
  restaurants.csv       restaurant_id       Quasi-identifier                                                                 Internal business identifier; restrict access.
  restaurants.csv             cuisine        Non-identifying                                                                                          Retain for modelling.
  restaurants.csv              rating        Non-identifying                                                                                          Retain for modelling.
  restaurants.csv        avg_prep_min        Non-identifying                                                                                          Retain for modelling.
  restaurants.csv          price_tier        Non-identifying                                                                                          Retain for modelling.
    customers.csv         customer_id       Quasi-identifier                                                                              Pseudonymise and restrict access.
    customers.csv                city       Quasi-identifier                                                                  Use in aggregate; avoid individual profiling.
    customers.csv      monthly_orders       Quasi-identifier                                                                 Behavioural profile; aggregate where possible.
    customers.csv avg_order_value_inr       Quasi-identifier                                                                          Behavioural profile; restrict access.
    customers.csv         promo_share       Quasi-identifier                                                                 Behavioural profile; aggregate where possible.
    customers.csv    late_night_share       Quasi-identifier                                                              Behavioural profile; avoid individual disclosure.
anomaly_truth.csv            order_id       Quasi-identifier                                                        Pseudonymise; restrict access; use only for evaluation.
 interactions.csv             user_id       Quasi-identifier                                                                                 Pseudonymise; restrict access.
 interactions.csv       restaurant_id       Quasi-identifier                                                                                  Internal business identifier.
 interactions.csv              rating        Non-identifying                                                                           Retain for recommendation modelling.
      tickets.csv           ticket_id       Quasi-identifier                                                                              Pseudonymise and restrict access.
      tickets.csv                text Direct identifier risk Free text may contain names, phone numbers, addresses or other personal information; redact before processing.
      tickets.csv            category        Non-identifying                                                             Retain for classification; review rare categories.
 help_center.json              doc_id        Non-identifying                                                                         Retain as a policy-document reference.
 help_center.json                text        Non-identifying                                             Review periodically to ensure no personal information is included.
  golden_set.json            question Direct identifier risk                                              Check for personal information; redact before storing or sharing.
  golden_set.json     expected_doc_id        Non-identifying                                                                             Retain as an evaluation reference.

## Privacy concepts

**Pseudonymisation:** Replacing direct identifiers with artificial identifiers, such as replacing a customer ID with a random token. The data may still be re-identified if a separate mapping is available.

**Anonymisation:** Irreversibly transforming data so that individuals cannot reasonably be identified, directly or indirectly. Simply removing names is not sufficient.

## Logging privacy

The API structured prediction logs record timestamp, model version, endpoint, prediction, confidence and latency. They do not record raw request bodies. The verification test confirmed that no raw request body was written.

The current logging design does not intentionally record customer IDs, restaurant IDs, names, phone numbers or payment credentials.

## Privacy controls

1. Pseudonymise customer, order and ticket identifiers where linkage is required.
2. Redact names, phone numbers, addresses and payment details from support text.
3. Restrict access to raw datasets and maintain access controls.
4. Use aggregated city-level and customer-level statistics for reporting.
5. Define retention periods and securely delete data when no longer required.
6. Do not treat pseudonymised data as anonymous.

## Limitations

This is a schema-level privacy audit. It classifies columns based on their names and intended use; it does not prove that every record is free of personal information. Free-text fields require content-level scanning.