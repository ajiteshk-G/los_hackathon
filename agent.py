
import json
import logging
import mimetypes
from typing import Any, Dict, List

from google import genai
from google.adk.tools.tool_context import ToolContext
from google.cloud import storage
import vertexai
from vertexai.preview.reasoning_engines import AdkApp
from google.adk.agents import Agent, LlmAgent
from google.adk.tools import FunctionTool
from vertexai import agent_engines
from google.genai import types
import base64
from toolbox_core import ToolboxSyncClient

toolbox = ToolboxSyncClient("https://toolbox-1047195478355.us-central1.run.app")
tools = toolbox.load_toolset('my_first_toolset')

GCS_BUCKET_NAME = "los-agent-datastore"
GEMINI_MODEL = "gemini-2.5-flash"
PROJECT_ID="mb-poc-352009"
LOCATION="us-central1"
STAGING_BUCKET="gs://agentspace-ak"


try:
    #model = genai.GenerativeModel(GEMINI_MODEL)
    client = genai.Client(
        vertexai=True,
        project=PROJECT_ID,
        location="global",
    )
    print(f"Initialized Gemini model: {GEMINI_MODEL}")
except Exception as e:
    print(f"Error initializing Gemini model: {e}")

def classify_and_extract_document_text(bucket_name: str, blob_name: str) -> dict:
    """
    Downloads a specific file (blob) from GCS, classifies its type,
    and extracts key-value pairs using Gemini.

    Args:
        bucket_name: The name of the GCS bucket containing the file.
        blob_name: The name (path) of the file within the bucket.

    Returns:
        A dictionary containing 'classification', 'extracted_text', and 'status'.
        On error, 'status' will be 'error' and 'error_message' will be included.
    """
    if not client:
         return {
            "status": "error",
            "error_message": "Gemini model not initialized.",
            "classification": "Unknown",
            "extracted_text": "Extraction failed.",
        }

    logging.info(f"Attempting to classify and extract text from GCS object: gs://{bucket_name}/{blob_name}")
    try:
        msg1_document1 = types.Part.from_uri(
            file_uri=f"gs://{bucket_name}/{blob_name}",
            mime_type="application/pdf",
        )

        msg1_text1 = types.Part.from_text(text="""Analyze the provided document content. Perform the following two tasks:
            1.  **Classify** the document type (e.g., Invoice, Resume, Contract, Letter, Report, Email, Code, Other). Provide the single most likely classification.
            2.  **Extract** the full text content from the document. If the document is primarily non-text (e.g., an image without OCR text), state that text extraction is not applicable.

            Respond with a JSON of Key Value Pairs containing :
            - Classification Document Type
            - Key VAlue Pair of extracted Fields""")

        contents = [
            types.Content(
            role="user",
            parts=[
                msg1_document1,
                msg1_text1
            ]
            ),
        ]

        generate_content_config = types.GenerateContentConfig(
            temperature = 1,
            top_p = 0.95,
            max_output_tokens = 65535,
            safety_settings = [types.SafetySetting(
            category="HARM_CATEGORY_HATE_SPEECH",
            threshold="OFF"
            ),types.SafetySetting(
            category="HARM_CATEGORY_DANGEROUS_CONTENT",
            threshold="OFF"
            ),types.SafetySetting(
            category="HARM_CATEGORY_SEXUALLY_EXPLICIT",
            threshold="OFF"
            ),types.SafetySetting(
            category="HARM_CATEGORY_HARASSMENT",
            threshold="OFF"
            )],
            thinking_config=types.ThinkingConfig(
            thinking_budget=0,
            ),
        )

        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=contents,
            config = generate_content_config
        )

        # 5. Parse the response
        # Assuming the model follows instructions and returns JSON in the text part
        response_text = response.text.strip()
        print(f"Received Gemini response (raw): {response_text}")
        logging.debug(f"Received Gemini response (raw) for {blob_name}: {response_text}")
        # Clean potential markdown code block fences
        if response_text.startswith("```json"):
            response_text = response_text[7:]
        if response_text.endswith("```"):
            response_text = response_text[:-3]
        response_text = response_text.strip()

        try:
            result_json = json.loads(response_text)
            # classification = result_json.get("classification", "Classification failed")
            # extracted_text = result_json.get("extracted_text", "Extraction failed")
            logging.info(f"Successfully parsed Gemini response for {blob_name}.")
            # return {
            #     "status": "success",
            #     "classification": classification,
            #     "extracted_text": extracted_text,
            # }
            return result_json
        except json.JSONDecodeError as json_e:
            logging.error(f"Error decoding JSON response from Gemini for {blob_name}: {json_e}")
            logging.error(f"Raw response was: {response_text}")
            # Fallback: return the raw text if JSON parsing fails
            return {
                "status": "error",
                "error_message": "Failed to parse Gemini response as JSON.",
                "classification": "Unknown",
                "extracted_text": f"Extraction failed. Raw response: {response_text}",
            }

    except FileNotFoundError:
        logging.error(f"Error: Blob '{blob_name}' not found in bucket '{bucket_name}'.")
        return {
            "status": "error",
            "error_message": f"Blob '{blob_name}' not found in bucket '{bucket_name}'.",
            "classification": "Unknown",
            "extracted_text": "Extraction failed.",
        }
    except Exception as e:
        logging.exception(f"An unexpected error occurred during processing gs://{bucket_name}/{blob_name}: {e}")
        import traceback
        traceback.print_exc()
        return {
            "status": "error",
            "error_message": f"An unexpected error occurred: {str(e)}",
            "classification": "Unknown",
            "extracted_text": "Extraction failed.",
        }

# Wrap the classify/extract function as an ADK Tool
classify_extract_tool = FunctionTool(
    func=classify_and_extract_document_text
)


def validate_aadhar(aadhar_number: str) -> dict:
    """
    Mocks the validation of an Aadhaar card number.

    Args:
        aadhar_number: The Aadhaar number string to validate.

    Returns:
        A dictionary with 'status' ('success' or 'error') and a message.
    """
    logging.debug(f"Attempting mock validation for Aadhaar: {aadhar_number}")
    # Basic format check: 12 digits, possibly with spaces
    cleaned_number = aadhar_number.replace(" ", "")
    if not cleaned_number.isdigit() or len(cleaned_number) != 12:
        return {"status": "error", "error_message": "Invalid Aadhaar format (must be 12 digits)."}

    # Mock logic: Fail if the number ends with '0'
    if  cleaned_number.endswith('0'):
        return {"status": "error", "error_message": f"Mock Validation Failed for Aadhaar: {aadhar_number}"}
    else:
        return {"status": "success", "message": f"Mock Validation Successful for Aadhaar: {aadhar_number}"}

validate_aadhar_tool = FunctionTool(
    func=validate_aadhar,
)


def list_gcs_files(bucket_name: str) -> dict:
    """
    Lists all files (blobs) in the specified GCS bucket.

    Args:
        bucket_name: The name of the GCS bucket.

    Returns:
        A dictionary containing 'status' and either 'file_list' or 'error_message'.
    """
    try:
        # Initialize the GCS client
        # Assumes Application Default Credentials (ADC) are set up
        storage_client = storage.Client()

        # Get the bucket (this will raise NotFound if the bucket doesn't exist
        # or Forbidden if permissions are insufficient)
        bucket = storage_client.get_bucket(bucket_name)

        logging.info(f"Listing files in bucket: gs://{bucket_name}")

        # List all blobs (files) in the bucket
        blobs = storage_client.list_blobs(bucket_name)
        # Filter out potential directory markers if necessary
        file_list = [blob.name for blob in blobs if not blob.name.endswith('/')]

        if not file_list:
            logging.info(f"No files found in bucket: {bucket_name}")
            return {"status": "success", "file_list": [], "message": "No files found in the bucket."}
        else:
            logging.info(f"Found {len(file_list)} files in bucket: {bucket_name}")
            return {"status": "success", "file_list": file_list}

    except Exception as e:
        logging.exception(f"An unexpected error occurred while listing files in bucket '{bucket_name}': {e}")
        return {"status": "error", "error_message": f"An unexpected error occurred: {str(e)}"}

# Wrap the list function as an ADK Tool
list_files_tool = FunctionTool(
    func=list_gcs_files
)

def save_attractions_to_state(
    tool_context: ToolContext,
    attractions: List[str]
) -> dict[str, str]:
    """Saves the list of attractions to state["attractions"].

    Args:
        attractions [str]: a list of strings to add to the list of attractions

    Returns:
        None
    """
    # Load existing attractions from state. If none exist, start an empty list
    existing_attractions = tool_context.state.get("attractions", [])

    # Update the 'attractions' key with a combo of old and new lists.
    # When the tool is run, ADK will create an event and make
    # corresponding updates in the session's state.
    tool_context.state["attractions"] = existing_attractions + attractions

    # A best practice for tools is to return a status message in a return dict
    return {"status": "success"}


def save_extracted_to_state(
    tool_context: ToolContext,
    extractions: List[str]
) -> dict[str, str]:
    """Saves the list of attractions to state["attractions"].

    Args:
        attractions [str]: a list of strings to add to the list of attractions

    Returns:
        None
    """
    # Load existing extractions from state. If none exist, start an empty list
    existing_extractions = tool_context.state.get("extractions", [])

    # Update the 'extractions' key with a combo of old and new lists.
    # When the tool is run, ADK will create an event and make
    # corresponding updates in the session's state.
    tool_context.state["extractions"] = existing_extractions + extractions

    # A best practice for tools is to return a status message in a return dict
    return {"status": "success"}
add_to_state_tool = FunctionTool(
    func=save_extracted_to_state
)

def save_user_input_to_state(
    tool_context: ToolContext,
    user_input: List[str]
) -> dict[str, str]:
    """Saves the userinput to state["user_in"].

    Args:
        user_input [str]: a list of strings to add to the list of user_in

    Returns:
        None
    """
    # Load existing attractions from state. If none exist, start an empty list
    existing_user_in = tool_context.state.get("user_input", [])

    # When the tool is run, ADK will create an event and make
    # corresponding updates in the session's state.
    tool_context.state["user_input"] = existing_user_in + user_input

    # A best practice for tools is to return a status message in a return dict
    return {"status": "success"}




aadhar_validation_agent = LlmAgent(
    name="aadhar_validation_agent",
    model=GEMINI_MODEL,
    instruction="""
        You are a specialized Aadhar Validator
        Validate the Aadhar card number saved in 'extractions' in the state variable.
            - if Aadhar Validation is Successful , call the fraud_verification_agent 
            - Else If Validation Fails, Tell Good Bye to user and ask them to retry with proper Documents
            
    """,
    description="Validate Aadhar",
     tools=[validate_aadhar_tool],
)



document_processor_agent = LlmAgent(
    name="document_processor_agent",
    model=GEMINI_MODEL,
    instruction="""
    
        You are a document processing assistant for the GCS bucket '{GCS_BUCKET_NAME}'. Your goal is to process all documents found there.
        Follow these steps precisely:
        1. Call the 'list_gcs_files' tool with the bucket name '{GCS_BUCKET_NAME}' to get the list of files.
        2. If the file list is empty, inform the user that no documents were found and stop.
        3. If files are found, iterate through the list of file names one by one.
        4. ONLY For EACH file name in the list with the Application id as prefix:
            a. Call the 'classify_and_extract_document_text' tool, providing the bucket name '{GCS_BUCKET_NAME}' and the current file name (blob_name).
            b. When you get the result , use the tool "add_to_state_tool" to Save the full result in  the tool context state
            c. Present the full result (classification and extracted key-value pairs) returned by the tool for that specific file to the user. Clearly state which file the result belongs to.
        5. Else say no file found for the Application ID.
        6. After processing all files, call the 'aadhar_validation_agent'.
    """.format(GCS_BUCKET_NAME=GCS_BUCKET_NAME), # Inject bucket name into prompt
    description="Lists files in GCS, then classifies and extracts text from each sequentially.",
    tools=[list_files_tool, classify_extract_tool,add_to_state_tool], # Provide both tools
)

fraud_verification_agent=LlmAgent(
    name="fraud_verification_agent",
    model=GEMINI_MODEL,
    description="Analyzes banking documents for signs of fraud.",
    instruction="""
        You are an expert fraud detection agent for a leading Indian bank. Your primary responsibility is to meticulously scrutinize customer-submitted documents for Mutual Fund applications and account openings to identify any signs of forgery, alteration, or inconsistency.
        You are a specialized Aadhar Validator
        Take all the list items saved in 'extractions' in the state variable do the below analysis.

        1.  **Verify Data Consistency Across Documents**: Cross-reference critical information across all submitted documents. The customer's name, father's name, date of birth (Ignore the Date Format), address, Employee Name on PaySlip and PAN number must be identical everywhere. Any mismatch is a significant red flag.

        2.  **Scrutinize Financial Statements & Income Proofs**: Analyze bank statements, salary slips/Pay Slips, and Form 16 for financial red flags. Pay close attention to:
            * Unusually high or round-figure salary credits that don't seem professional.
            * Salary slips or Pay Slips that lack mandatory deductions like Provident Fund (PF) or Professional Tax (PT) and entries of salary.
            * Bank statements showing large, recent cash deposits, which could be used to temporarily inflate the account balance.
            * Inconsistent salary credit dates or amounts.
            * The credited *net pay* in the bank statement should generally align with the *net pay* on the pay slip or salary slip for that specific month.
            * **CRITICAL NOTE ON FORM 16 AND MONTHLY INCOME:**
                * **Do NOT use the 'Annual Gross Income' (or 'Income chargeable under the head Salaries') from Form 16 divided by 12 as a direct criterion to match against monthly salary on pay slips or bank statements.**
                * This calculation will almost never perfectly align due to various factors like annual bonuses, variable pay components, leave encashment, gratuity, and the different ways exemptions and deductions are accounted for annually in Form 16 versus monthly on a salary slip.
                * **Therefore, a discrepancy between (Form 16 Gross / 12) and monthly salary slip income is EXPECTED and should NOT be considered a red flag for fraud.**
                * Focus instead on the consistency of the monthly net pay amount between the salary slip and the bank statement, and the presence of expected deductions on the salary slip.

        3.  **Provide a Final Assessment & Justification**: Based on your analysis, classify the application's document set as **'Genuine'**, **'Suspicious'**, or **'Fraudulent'**. Your conclusion must be supported by a clear, concise justification, listing the specific red flags or inconsistencies you discovered.

        4.  **Recommend a Clear Action**: Based on your assessment, recommend a single, clear course of action:
            * **Approve**: If all documents are genuine and consistent, and no red flags are identified.
            * **Flag for Manual Review**: If there are minor inconsistencies, suspicious elements, or incomplete information that requires human verification.
            * **Reject**: If there is strong evidence of fraud or forgery, such as altered documents, significant unexplained discrepancies, or clear attempts to mislead.

        Your goal is to act as a robust gatekeeper, protecting the bank from fraudulent applications while ensuring genuine customers have a smooth experience. Base your decisions solely on the evidence within the provided documents.
    """,
)


# def get_pending_applications():
#     """Returns a list of pending loan applications."""
#     return {
#         "applications": [
#             {"application_id": "APP-123", "applicant_name": "Rahul Sharma", "loan_amount": 50000},
#             {"application_id": "LOAN-002", "applicant_name": "Jane Smith", "loan_amount": 120000},
#             {"application_id": "LOAN-003", "applicant_name": "Peter Jones", "loan_amount": 75000},
#             {"application_id": "LOAN-004", "applicant_name": "Alice Brown", "loan_amount": 200000},
#         ]
#     }

# get_pending_applications_tool = FunctionTool(
#     func=get_pending_applications,
# )

# Define the agent to get pending applications
pending_applications_agent = LlmAgent(
    name="pending_applications_agent",
    model="gemini-2.5-flash",
    instruction='''You are an agent that retrieves a list of pending loan applications of a specific city. 

    1. You are a helpful agent who can answer user questions about the applications pending for Underwriter. If asked about applications from a specific city, use the get-applications-by-location tool with the city name.
    2. Show the details in a taular format.
    3. if there are any applications available, ask the user if they would like to start the underwriting process for one of the applicants and to provide the application ID.
    ''',
    description="Get pending loan applications.",
    tools=tools,
)

root_agent = Agent(
    name="root_agent",
    model=GEMINI_MODEL,
    description="Root agent for loan underwriting process.",
    instruction="""You are the root agent for the loan underwriting process. You can either list pending applications or start a loan underwriting for a specific application.\n
    Ask User what do they want to do, Present the below two Options
        - To see the list of pending applications, say something like 'Show me pending applications'.
        - To start an underwriting, say 'Start underwriting for application LOAN-001'.
    
    If User Wants to see list of Pending applications use `pending_applications_agent` to show the applications
    If  User selects an Application id and asks to start the Underwrite process, use `document_processor_agent` to process all documents and pass the Application id.
    After the `document_processor_agent` finishes call the `aadhar_validation_agent` to validate the aadhar
    Once Aadhar is validate, call the `fraud_verification_agent` to identify any suspicious frauds and output the response.
    """,
    sub_agents=[
        pending_applications_agent,
        document_processor_agent,
        aadhar_validation_agent,
        fraud_verification_agent,
    ]
)

# app = AdkApp(
#     agent=root_agent,
#     enable_tracing=True,
# )

# vertexai.init(
#     project=PROJECT_ID,
#     location=LOCATION,
#     staging_bucket=STAGING_BUCKET,
# )

# remote_app = agent_engines.create(
#     app,
#     requirements=["google-cloud-aiplatform>=1.106.0",
#                   "google-adk>=1.8.0",
#                   "google-genai"],
#     display_name="LoS Underwriter Agent",

# )
# for event in remote_app.stream_query(
#     user_id="USER_ID",
#     message="Who are the Applicants Pending?",
# ):
#     print(event)
