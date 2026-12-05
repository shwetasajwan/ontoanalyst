
ONTOLOGY = {

"IdentifierFeature": """
Definition:
Represents unique identifiers used to distinguish one entity or record from another in structured datasets. These attributes uniquely identify customers, products, transactions, invoices, orders, or any database record.

Purpose:
Provides uniqueness, enables entity resolution, duplicate detection, record linkage, joins between tables, and traceability.

Typical Dataset Columns:
order_id
customer_id
invoice_id
transaction_id
payment_id
shipment_id
tracking_id
reference_id
uuid
serial_no
record_id
employee_id
supplier_id
product_id

Keywords:
identifier
id
primary key
foreign key
unique id
reference number
tracking number
record id
entity id
uuid
serial number
unique code
registration number

Synonyms:
Record Identifier
Entity Identifier
Primary Identifier
Unique Key
Reference Code
Tracking Code

Related Concepts:
OrderFeature
CustomerFeature
TransactionFeature
DocumentFeature

Typical Analyses:
Duplicate Detection
Entity Resolution
Record Linking
Master Data Management
Fraud Detection
""",

"OrganizationFeature": """
Definition:
Represents organizations, companies, manufacturers, retailers, vendors, suppliers and business entities involved in operations.

Purpose:
Used to identify organizations participating in business transactions or operational workflows.

Typical Dataset Columns:
company
organization
vendor
supplier
manufacturer
retailer
merchant
business_name
enterprise

Keywords:
company
organization
enterprise
firm
business
vendor
supplier
manufacturer
merchant
retailer
agency
institution
corporation

Synonyms:
Business Entity
Corporate Entity
Enterprise
Commercial Organization

Related Concepts:
SupplierFeature
ProductFeature
CustomerFeature

Typical Analyses:
Vendor Analysis
Supplier Performance
Company Comparison
Market Share Analysis
""",

"CustomerFeature": """
Definition:
Represents customers, clients, subscribers, buyers and consumers interacting with an organization.

Purpose:
Supports customer profiling, segmentation and behavioral analysis.

Typical Dataset Columns:
customer
customer_name
customer_type
buyer
consumer
client
subscriber

Keywords:
customer
buyer
consumer
client
subscriber
member
shopper
loyalty member
customer segment

Synonyms:
Client
Buyer
Consumer
Purchaser
Subscriber

Related Concepts:
DemographicFeature
BehaviorFeature
PaymentFeature

Typical Analyses:
Customer Segmentation
Customer Lifetime Value
Retention Analysis
Customer Journey Analysis
""",

"SupplierFeature": """
Definition:
Represents suppliers, wholesalers, distributors and procurement entities providing products or services.

Purpose:
Supports procurement optimization and supplier performance evaluation.

Typical Dataset Columns:
supplier
vendor
wholesaler
distributor
manufacturer

Keywords:
supplier
vendor
procurement
sourcing
wholesaler
manufacturer
distributor

Synonyms:
Vendor
Business Partner
Procurement Partner

Related Concepts:
OrganizationFeature
InventoryFeature

Typical Analyses:
Supplier Performance
Vendor Ranking
Procurement Analysis
Supply Chain Analysis
""",

"EmployeeFeature": """
Definition:
Represents employees, managers, executives and operational staff.

Purpose:
Supports workforce analytics and organizational management.

Typical Dataset Columns:
employee_id
employee_name
staff
manager
department

Keywords:
employee
staff
manager
executive
worker
salesperson
officer

Synonyms:
Staff Member
Personnel
Workforce

Related Concepts:
OrganizationFeature
PerformanceFeature

Typical Analyses:
Employee Performance
Department Analysis
Productivity Analysis
""",

"ProductFeature": """
Definition:
Represents products, items, merchandise and goods sold or managed by an organization.

Purpose:
Supports product management, inventory tracking and sales analytics.

Typical Dataset Columns:
product
product_name
sku
brand
item
model

Keywords:
product
item
merchandise
sku
catalog
brand
stock keeping unit

Synonyms:
Item
Goods
Merchandise

Related Concepts:
CategoryFeature
PricingFeature
InventoryFeature

Typical Analyses:
Product Performance
Product Recommendation
Sales Analysis
Inventory Analysis
""",

"CategoryFeature": """
Definition:
Represents categories, classifications and grouping of products or services.

Purpose:
Supports grouping and comparative analysis.

Typical Dataset Columns:
category
product_category
department
segment
classification

Keywords:
category
segment
group
family
department
classification
type

Synonyms:
Classification
Grouping
Segment

Related Concepts:
ProductFeature
MarketingFeature

Typical Analyses:
Category-wise Sales
Category Ranking
Category Profitability
""",

"BrandFeature": """
Definition:
Represents commercial brands and trademarks associated with products.

Purpose:
Supports brand performance and competitive analysis.

Typical Dataset Columns:
brand
brand_name
brand_type
manufacturer_brand

Keywords:
brand
brand_name
label
manufacturer
brand_type

Synonyms:
Trademark
Commercial Brand

Related Concepts:
ProductFeature
OrganizationFeature

Typical Analyses:
Brand Performance
Brand Comparison
Brand Popularity
""",
"OrderFeature": """
Definition:
Represents customer orders, purchase requests, sales orders, bookings,
and order lifecycle information generated during business transactions.

Purpose:
Captures information related to order creation, processing,
status tracking, fulfillment, and completion.

Typical Dataset Columns:
order
order_id
order_number
order_status
purchase_order
sales_order
booking_id
cart_id

Keywords:
order
purchase
sales order
booking
purchase order
customer order
order number
order status
checkout
shopping cart

Synonyms:
Purchase Order
Sales Order
Customer Order
Booking
Transaction Order

Related Concepts:
CustomerFeature
TransactionFeature
PaymentFeature
DeliveryFeature

Typical Analyses:
Order Analysis
Order Status Analysis
Order Volume Analysis
Fulfillment Analysis
Order Lifecycle Analysis
""",

"TransactionFeature": """
Definition:
Represents financial or business transactions between customers
and organizations.

Purpose:
Supports transaction monitoring, financial auditing,
payment reconciliation and fraud detection.

Typical Dataset Columns:
transaction
transaction_id
invoice
invoice_number
receipt
receipt_number
transaction_reference

Keywords:
transaction
invoice
receipt
billing
payment transaction
financial transaction
transaction number

Synonyms:
Business Transaction
Financial Transaction
Commercial Transaction

Related Concepts:
OrderFeature
PaymentFeature
MonetaryFeature

Typical Analyses:
Transaction Analysis
Fraud Detection
Transaction Monitoring
Revenue Analysis
Payment Success Analysis
""",

"PaymentFeature": """
Definition:
Represents payment methods, payment modes and financial settlement
information used during commercial transactions.

Purpose:
Supports payment analytics, digital payment adoption,
payment success monitoring and reconciliation.

Typical Dataset Columns:
payment
payment_method
payment_mode
payment_status
upi
cash
wallet
credit_card
debit_card
net_banking
bank_transfer

Keywords:
payment
payment method
payment mode
cash
upi
wallet
credit card
debit card
bank transfer
online payment
digital payment

Synonyms:
Transaction Payment
Payment Option
Settlement Method

Related Concepts:
TransactionFeature
MonetaryFeature
OrderFeature

Typical Analyses:
Payment Method Analysis
Payment Success Rate
Digital Payment Adoption
Revenue Collection
""",

"PricingFeature": """
Definition:
Represents product pricing, selling price, cost price
and pricing strategy information.

Purpose:
Supports price optimization, profitability analysis,
pricing comparison and competitive pricing.

Typical Dataset Columns:
price
selling_price
base_price
final_price
unit_price
cost_price
mrp
list_price

Keywords:
price
selling price
cost price
unit price
base price
final price
mrp
pricing

Synonyms:
Product Price
Market Price
Selling Cost

Related Concepts:
MonetaryFeature
DiscountFeature
ProductFeature

Typical Analyses:
Price Analysis
Price Optimization
Competitive Pricing
Profit Margin Analysis
""",

"MonetaryFeature": """
Definition:
Represents all financial values associated with business activities.

Purpose:
Captures revenue, sales, profit, cost, tax,
currency and monetary measurements used
to evaluate financial performance.

Typical Dataset Columns:
revenue
sales
income
turnover
profit
loss
tax
amount
order_value
transaction_amount
currency
total_price

Keywords:
revenue
sales
income
turnover
profit
loss
amount
currency
financial value
money
transaction amount
tax

Synonyms:
Financial Metric
Business Revenue
Monetary Value
Financial Amount

Related Concepts:
PricingFeature
TransactionFeature
PaymentFeature

Typical Analyses:
Revenue Analysis
Profit Analysis
Financial Performance
Business Intelligence
Trend Analysis
""",

"DiscountFeature": """
Definition:
Represents discounts, offers, coupons,
rebates and promotional incentives.

Purpose:
Measures pricing strategies and promotional effectiveness.

Typical Dataset Columns:
discount
discount_percent
discount_applied
coupon
voucher
rebate
offer
cashback

Keywords:
discount
coupon
voucher
promotion
rebate
cashback
markdown
offer

Synonyms:
Price Reduction
Sales Promotion
Promotional Discount

Related Concepts:
PricingFeature
MarketingFeature
MonetaryFeature

Typical Analyses:
Discount Impact Analysis
Promotion Effectiveness
Revenue Lift Analysis
Customer Response Analysis
""",

"QuantityFeature": """
Definition:
Represents quantities, counts, volumes,
inventory units and measurable amounts.

Purpose:
Supports stock monitoring, sales volume analysis,
capacity planning and inventory optimization.

Typical Dataset Columns:
quantity
units
units_sold
items_count
count
volume
pieces
stock_quantity

Keywords:
quantity
count
units
volume
pieces
stock
inventory quantity

Synonyms:
Item Count
Sales Volume
Quantity Sold

Related Concepts:
InventoryFeature
ProductFeature
OrderFeature

Typical Analyses:
Sales Volume Analysis
Quantity Distribution
Demand Analysis
Inventory Consumption
""",

"InventoryFeature": """
Definition:
Represents warehouse inventory, stock levels,
storage information and replenishment operations.

Purpose:
Supports warehouse optimization,
inventory management and stock forecasting.

Typical Dataset Columns:
inventory
warehouse
stock
stock_level
inventory_pressure
reorder_level
storage_capacity

Keywords:
inventory
warehouse
stock
storage
replenishment
stock level
capacity
warehouse management

Synonyms:
Warehouse Inventory
Stock Management
Inventory Storage

Related Concepts:
ProductFeature
QuantityFeature
LogisticsFeature

Typical Analyses:
Inventory Optimization
Warehouse Analysis
Stock Prediction
Inventory Turnover
Demand Forecasting
""",
"MarketingFeature": """
Definition:
Represents marketing campaigns, advertisements, promotional activities,
customer acquisition strategies and engagement initiatives.

Purpose:
Supports campaign performance measurement, customer acquisition analysis,
conversion tracking and marketing effectiveness.

Typical Dataset Columns:
campaign
campaign_name
marketing
advertisement
promotion
sales_event
clicks
impressions
conversion_rate

Keywords:
marketing
campaign
advertisement
promotion
sales event
digital marketing
email campaign
social media
conversion
engagement
CTR
lead generation

Synonyms:
Marketing Campaign
Advertising Campaign
Promotional Activity
Customer Acquisition

Related Concepts:
DiscountFeature
BehaviorFeature
CustomerFeature

Typical Analyses:
Campaign Performance Analysis
Conversion Analysis
Customer Acquisition Analysis
Marketing ROI
Promotion Effectiveness
""",

"MarketFeature": """
Definition:
Represents market conditions, competitors, demand, supply and
external business environment.

Purpose:
Supports competitive intelligence and market trend analysis.

Typical Dataset Columns:
market
competition
competition_intensity
market_share
competitor
industry
demand
supply

Keywords:
market
competition
competitor
industry
market share
market trend
business environment
consumer demand
supply

Synonyms:
Business Market
Competitive Environment
Industry Analysis

Related Concepts:
MarketingFeature
PricingFeature

Typical Analyses:
Market Analysis
Competitor Analysis
Demand Forecasting
Market Trend Analysis
""",

"RatingFeature": """
Definition:
Represents numerical ratings, scores and quality assessments
provided by customers or systems.

Purpose:
Measures customer satisfaction, service quality and product quality.

Typical Dataset Columns:
rating
customer_rating
delivery_partner_rating
seller_rating
quality_score

Keywords:
rating
score
stars
quality
customer rating
review score
performance score

Synonyms:
Evaluation Score
Quality Rating
Customer Score

Related Concepts:
ReviewFeature
PerformanceFeature

Typical Analyses:
Rating Distribution
Quality Analysis
Customer Satisfaction
Performance Ranking
""",

"ReviewFeature": """
Definition:
Represents textual customer reviews, feedback and comments.

Purpose:
Supports opinion mining and sentiment analysis.

Typical Dataset Columns:
review
feedback
comment
testimonial
remarks
review_text

Keywords:
review
feedback
comment
opinion
testimonial
remarks
experience

Synonyms:
Customer Feedback
Opinion
Review Text

Related Concepts:
RatingFeature
CustomerFeature

Typical Analyses:
Sentiment Analysis
Opinion Mining
Customer Feedback Analysis
Text Analytics
""",

"PerformanceFeature": """
Definition:
Represents key performance indicators (KPIs), operational metrics
and business efficiency measurements.

Purpose:
Measures organizational, operational and business performance.

Typical Dataset Columns:
performance
efficiency
accuracy
productivity
kpi
metric
benchmark

Keywords:
performance
efficiency
accuracy
productivity
KPI
metric
benchmark
quality score

Synonyms:
Business Performance
Operational Performance
Performance Indicator

Related Concepts:
OrderFeature
InventoryFeature
RatingFeature

Typical Analyses:
KPI Dashboard
Performance Analysis
Efficiency Analysis
Benchmark Comparison
""",

"RiskFeature": """
Definition:
Represents business risks, fraud indicators, anomalies and compliance issues.

Purpose:
Supports fraud detection, anomaly detection and risk assessment.

Typical Dataset Columns:
risk
fraud
anomaly
outlier
default
failure
compliance

Keywords:
risk
fraud
anomaly
outlier
default
failure
compliance
security
cyber risk

Synonyms:
Business Risk
Fraud Risk
Operational Risk

Related Concepts:
TransactionFeature
PerformanceFeature

Typical Analyses:
Risk Assessment
Fraud Detection
Anomaly Detection
Compliance Monitoring
""",

"CommunicationFeature": """
Definition:
Represents communication channels and customer contact information.

Purpose:
Supports customer engagement and communication analytics.

Typical Dataset Columns:
email
phone
mobile
contact
notification
message

Keywords:
email
phone
mobile
SMS
notification
contact
message
communication

Synonyms:
Contact Information
Communication Channel

Related Concepts:
CustomerFeature
MarketingFeature

Typical Analyses:
Communication Analysis
Notification Analysis
Customer Contact Analysis
""",

"ServiceFeature": """
Definition:
Represents customer service, technical support and complaint resolution.

Purpose:
Measures service quality and operational support performance.

Typical Dataset Columns:
service
support
ticket
complaint
resolution
response_time
helpdesk

Keywords:
support
service
ticket
complaint
resolution
helpdesk
response
customer care

Synonyms:
Customer Support
Help Desk
Service Desk

Related Concepts:
CommunicationFeature
CustomerFeature

Typical Analyses:
Support Analysis
Complaint Analysis
Resolution Time Analysis
Service Performance
""",

"DocumentFeature": """
Definition:
Represents documents, invoices, bills, receipts, contracts
and structured business records.

Purpose:
Supports document management and record analysis.

Typical Dataset Columns:
invoice
receipt
bill
contract
certificate
document
record
file

Keywords:
document
invoice
receipt
bill
contract
certificate
record
file
PDF

Synonyms:
Business Document
Commercial Record
Official Record

Related Concepts:
IdentifierFeature
TransactionFeature

Typical Analyses:
Document Classification
OCR Processing
Record Management
Document Retrieval
""",


"ChannelFeature": """
Definition:
Represents the channel through which products are sold,
customers interact or payments occur.

Purpose:
Supports omnichannel business analytics.

Typical Dataset Columns:
channel
sales_channel
platform
website
mobile_app
store
marketplace

Keywords:
channel
online
offline
website
mobile app
retail store
marketplace
social commerce

Synonyms:
Sales Channel
Business Channel

Related Concepts:
MarketingFeature
CustomerFeature

Typical Analyses:
Channel Performance
Omnichannel Analysis
Platform Comparison
""",

"EventFeature": """
Definition:
Represents business events, promotional events,
seasonal campaigns and operational milestones.

Purpose:
Supports event impact analysis and trend monitoring.

Typical Dataset Columns:
event
sales_event
festival
campaign_event
holiday

Keywords:
event
festival
promotion
sale
launch
holiday
season
campaign

Synonyms:
Business Event
Promotional Event

Related Concepts:
MarketingFeature
TemporalFeature

Typical Analyses:
Event Impact Analysis
Seasonal Analysis
Sales Event Analysis
""",

"ForecastFeature": """
Definition:
Represents predicted values, forecasts and future business estimates.

Purpose:
Supports predictive analytics and decision making.

Typical Dataset Columns:
forecast
predicted_sales
expected_demand
forecast_quantity

Keywords:
forecast
prediction
expected
future demand
forecast sales
estimated revenue

Synonyms:
Prediction
Forecasting
Business Forecast

Related Concepts:
TemporalFeature
MarketFeature
PerformanceFeature

Typical Analyses:
Sales Forecasting
Demand Forecasting
Revenue Prediction
Trend Prediction
""",
"DemographicFeature": """
Definition:
Represents socio-economic, geographic, and population attributes
of individuals or customer groups. These features describe
"who the customer is" from a demographic standpoint.

Purpose:
Enables customer segmentation, market targeting,
personalization strategies, and population-level analysis.

Typical Dataset Columns:
age
age_group
gender
date_of_birth
marital_status
family_size
household_size
income
income_range
education
education_level
occupation
employment_status
nationality
religion
language


Keywords:
demographic
age
gender
income
education
population
household
socioeconomic
customer profile
user profile

Synonyms:
Demographics
Population Attributes
Customer Profile Data
Socioeconomic Data
User Demographics

Related Concepts:
CustomerFeature
BehaviorFeature
MarketingFeature

Typical Analyses:
Customer Segmentation
Cohort Analysis
Target Audience Profiling
Market Segmentation
Geographic Distribution Analysis
Income-based Analysis
Age-group Analysis
Gender-based Analysis
Personalization & Recommendation
""", 
"GeographicFeature": """
Definition:
Represents spatial, regional, and location-based attributes that
describe where an entity, customer, transaction, organization,
or event is geographically situated.

Purpose:
Supports location intelligence, spatial analysis, regional
comparison, market expansion studies, logistics optimization,
territory management, and geospatial decision-making.

Typical Dataset Columns:
city
state
country
region
zone
district
province
county
territory
area
locality
location
address
street
postal_code
zipcode
pincode
latitude
longitude
geo_coordinates
gps_location
continent
branch_location
warehouse_location
store_location
delivery_location
pickup_location
customer_location
supplier_location
origin
destination
service_area

Keywords:
geography
geographic
location
place
city
state
country
region
territory
district
province
address
postal
zipcode
pincode
latitude
longitude
gps
coordinates
map
spatial
area
zone
locality

Synonyms:
Location Feature
Spatial Feature
Geospatial Feature
Regional Feature
Location Attribute
Geographic Attribute

Related Concepts:
CustomerFeature
OrganizationFeature
LogisticsFeature
MarketFeature
DeliveryFeature
SupplierFeature

Typical Analyses:
Regional Sales Analysis
State-wise Sales Analysis
City-wise Sales Analysis
Country-wise Analysis
Location Intelligence
Market Penetration Analysis
Territory Performance Analysis
Store Location Analysis
Warehouse Distribution Analysis
Delivery Zone Analysis
Route Optimization
Regional Customer Segmentation
Geospatial Clustering
Heatmap Analysis
Branch Performance Analysis
Location-based Recommendation
"""

}
